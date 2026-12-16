"""Reproduce the matched 40.0M-token nanochat d12 (FP8 + Value Embeddings) baseline used in README.md.

Needs a karpathy/nanochat checkout (measured at commit 92d63d4) and its PyTorch environment, plus the shards from
scripts/prep_fineweb.py. Data order, val sequences and 32,768 tokens/step match `yunagi --config configs/dense-135m.conf`.

  python scripts/bench_nanochat.py --nanochat ~/git/nanochat --mb 16 --log logs/nanochat_d12_fp8_mb16_40m.jsonl

`peak_gib` is torch.cuda.max_memory_allocated(). It excludes the CUDA context and the PyTorch cache, so compare engines
with the nvidia-smi increase over idle instead.
"""
import argparse, sys, os, math, time, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--nanochat", default="~/git/nanochat", help="Path to the karpathy/nanochat checkout")
ap.add_argument("--mb", type=int, default=16, choices=[1, 2, 4, 8, 16, 32, 64], help="Micro-batch size (grad accum = 64 / mb)")
ap.add_argument("--train", default=str(ROOT / "data" / "fw_train_1b.bin"))
ap.add_argument("--val", default=str(ROOT / "data" / "fw_val_4m.bin"))
ap.add_argument("--log", required=True, help="JSONL metrics output path (overwritten)")
args = ap.parse_args()
sys.path.insert(0, os.path.expanduser(args.nanochat))

import numpy as np
import torch
import torch.nn as nn
from nanochat.gpt import GPT, GPTConfig
from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training

torch.set_float32_matmul_precision("high")
torch.manual_seed(12345)
torch.cuda.manual_seed_all(12345)

TRAIN_PATH = args.train
VAL_PATH   = args.val
LOG_PATH   = args.log

SEQ_LEN = 512
MB = args.mb
GA = 64 // MB
TOKS_STEP = MB * SEQ_LEN * GA  # 32,768
NUM_STEPS = 1221               # 40,009,728 tokens (exact match to yunagi 40M)

# Exact same memmap + coprime bijection as yunagi / adamw_gold_40m
train_toks = np.memmap(TRAIN_PATH, dtype=np.uint16, mode="r")
val_toks   = np.memmap(VAL_PATH,   dtype=np.uint16, mode="r")
n_seq = (len(train_toks) - 1) // SEQ_LEN
stride = 999_983 % max(n_seq, 1)
if stride == 0:
    stride = 1
while n_seq > 1 and math.gcd(stride, n_seq) != 1:
    stride = (stride + 2) % n_seq
    if stride == 0:
        stride = 1

def read_batch_np(arr, starts):
    xs = np.empty((len(starts), SEQ_LEN), dtype=np.int32)
    ys = np.empty((len(starts), SEQ_LEN), dtype=np.int64)
    for j, s in enumerate(starts):
        sl = arr[s : s + SEQ_LEN + 1]
        xs[j] = sl[:-1]
        ys[j] = sl[1:]
    return (
        torch.from_numpy(xs).pin_memory().to("cuda", non_blocking=True),
        torch.from_numpy(ys).pin_memory().to("cuda", non_blocking=True),
    )

# Pre-build exact same 384 val sequences as yunagi eval_val_ppl
n_val_b = min(384 // MB, ((len(val_toks) - 1) // SEQ_LEN) // MB)
val_batches = []
for bi in range(n_val_b):
    starts = [(bi * MB + j) * SEQ_LEN for j in range(MB)]
    val_batches.append(read_batch_np(val_toks, starts))

cfg = GPTConfig(
    sequence_len=SEQ_LEN, vocab_size=32768,
    n_layer=12, n_head=12, n_kv_head=12, n_embd=768,
    window_pattern="L",
)
with torch.device("meta"):
    model = GPT(cfg)
model.to_empty(device="cuda")
model.init_weights()

n_total = sum(p.numel() for p in model.parameters())
n_mat   = sum(p.numel() for p in model.transformer.h.parameters())
param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

# Official nanochat FP8 conversion
def fp8_filter(mod, fqn):
    return isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and min(mod.in_features, mod.out_features) >= 128

fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")
convert_to_float8_training(model, config=fp8_cfg, module_filter_fn=fp8_filter)

# Official nanochat batch_lr_scale = sqrt(32768 / 524288) = 0.25, wd = 0.28 * 0.25 = 0.07
B_REF = 2**19
batch_lr_scale = (TOKS_STEP / B_REF) ** 0.5
wd_scaled = 0.28 * batch_lr_scale

opt = model.setup_optimizer(
    unembedding_lr=0.008 * batch_lr_scale,
    embedding_lr=0.3 * batch_lr_scale,
    matrix_lr=0.02 * batch_lr_scale,
    weight_decay=wd_scaled,
    scalar_lr=0.5 * batch_lr_scale,
)

# Official nanochat schedulers (scripts/base_train.py)
WARMUP_STEPS = 40
WARMDOWN_RATIO = 0.65
FINAL_LR_FRAC = 0.05

def get_lr_mult(it):
    warmdown_iters = round(WARMDOWN_RATIO * NUM_STEPS)
    if it < WARMUP_STEPS:
        return (it + 1) / WARMUP_STEPS
    elif it <= NUM_STEPS - warmdown_iters:
        return 1.0
    else:
        progress = (NUM_STEPS - it) / warmdown_iters
        return progress * 1.0 + (1.0 - progress) * FINAL_LR_FRAC

def get_muon_momentum(it):
    warmdown_iters = round(WARMDOWN_RATIO * NUM_STEPS)
    warmdown_start = NUM_STEPS - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

def get_wd(it):
    return wd_scaled * 0.5 * (1.0 + math.cos(math.pi * it / NUM_STEPS))

compiled_model = torch.compile(model, dynamic=False)

@torch.no_grad()
def eval_val_ppl():
    model.eval()
    tot_loss = 0.0
    for xv, yv in val_batches:
        tot_loss += model(xv, yv).item()
    model.train()
    return math.exp(min(tot_loss / len(val_batches), 20.0))

# Warmup torch.compile once (on dummy data) so we measure pure training time cleanly & report compile overhead separately
t_comp0 = time.perf_counter()
dummy_x = torch.randint(0, 32768, (MB, SEQ_LEN), device="cuda", dtype=torch.int32)
dummy_y = torch.randint(0, 32768, (MB, SEQ_LEN), device="cuda", dtype=torch.int64)
saved_sd = {k: v.clone() for k, v in model.state_dict().items()}
for _ in range(2):
    model.zero_grad(set_to_none=True)
    loss = compiled_model(dummy_x, dummy_y)
    loss.backward()
    opt.step()
torch.cuda.synchronize()
compile_sec = time.perf_counter() - t_comp0

# Reset model & optimizer cleanly after compile warmup!
model.load_state_dict(saved_sd)
del saved_sd, dummy_x, dummy_y
opt = model.setup_optimizer(
    unembedding_lr=0.008 * batch_lr_scale,
    embedding_lr=0.3 * batch_lr_scale,
    matrix_lr=0.02 * batch_lr_scale,
    weight_decay=wd_scaled,
    scalar_lr=0.5 * batch_lr_scale,
)
torch.cuda.reset_peak_memory_stats()

print(f"[nanochat d12 FP8 40M] total={n_total/1e6:.2f}M (mat={n_mat/1e6:.2f}M) | batch_lr_scale={batch_lr_scale:.3f} wd={wd_scaled:.4f} | compile_sec={compile_sec:.1f}s", flush=True)

p0 = eval_val_ppl()
print(f"  step=    0 (  0.0M tok) | val_ppl={p0:8.2f}", flush=True)
eval_steps = {25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, NUM_STEPS}

with open(LOG_PATH, "w") as log_f:
    log_f.write(json.dumps({"step": 0, "tokens": 0, "elapsed_sec": 0.0, "tok_per_sec": 0.0, "val_ppl": round(p0, 3), "compile_sec": round(compile_sec, 2)}) + "\n")
    log_f.flush()

    train_time = 0.0
    for step in range(1, NUM_STEPS + 1):
        it = step - 1
        lrm = get_lr_mult(it)
        muon_mom = get_muon_momentum(it)
        muon_wd = get_wd(it)
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g["kind"] == "muon":
                g["momentum"] = muon_mom
                g["weight_decay"] = muon_wd

        torch.cuda.synchronize()
        ts = time.perf_counter()
        model.zero_grad(set_to_none=True)
        seq_base = (step - 1) * (GA * MB)
        loss_val = 0.0
        for bi in range(GA):
            starts = [(((seq_base + bi * MB + j) * stride + 12345) % n_seq) * SEQ_LEN for j in range(MB)]
            xb, yb = read_batch_np(train_toks, starts)
            loss = compiled_model(xb, yb) / GA
            loss.backward()
            loss_val += loss.item()
        opt.step()
        torch.cuda.synchronize()
        train_time += time.perf_counter() - ts

        tok_n = step * TOKS_STEP
        tps = tok_n / max(train_time, 1e-3)
        if step in eval_steps:
            vp = eval_val_ppl()
            pk = torch.cuda.max_memory_allocated() / 1024**3
            print(f"  [step {step:5d}/{NUM_STEPS} | {tok_n/1e6:5.1f}M | {train_time:6.1f}s | {tps/1e3:6.1f}K tok/s] loss={loss_val:.3f} val_ppl={vp:7.2f} peak={pk:.2f}GiB", flush=True)
            log_f.write(json.dumps({
                "step": step, "tokens": tok_n,
                "elapsed_sec": round(train_time, 2),
                "tok_per_sec": round(tps, 1),
                "val_ppl": round(vp, 3),
                "peak_gib": round(pk, 2),
            }) + "\n")
            log_f.flush()

print(f"DONE! Final val_ppl={vp:.2f} in {train_time:.2f}s (+ {compile_sec:.1f}s compile) | avg={NUM_STEPS*TOKS_STEP/train_time/1e3:.1f}K tok/s", flush=True)
print(f"Peak VRAM: allocated={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB | reserved={torch.cuda.max_memory_reserved()/1024**3:.2f} GiB", flush=True)
