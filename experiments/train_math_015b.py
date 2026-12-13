#!/usr/bin/env python3
"""Tsuki-Math-0.15B: Deep-Tied 18-Layer <think> Math Reasoner (152.6M params)
trained on 1.00B tokens using our 400M-verified engine:
  - 8-bit CompactMuon SR (5 B/param on 2D hidden layers) + Compact-NAG SR (tied embed/norms)
  - Single-Pass Chunked Linear-CE (O(1) logits VRAM)
  - QK-Norm + Value Residuals + Tied Embeddings (127.4M reasoning body)
  - WSD schedule: 300-step warmup -> 750M Phase 1 stable -> 250M Phase 2 <think> annealing decay
  - Full resumable checkpoints + live math generation previews.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_gpt2_adamw_1b import RMSNorm, Block, apply_rope
from compact_muon import CompactMuon, chunked_linear_ce

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


class TsukiMath015B(nn.Module):
    def __init__(self, vocab=32768, d=768, l=18, h=12, d_ff=2048, seq_len=1024,
                 qk_norm=True, v_resid=True):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, l=l, h=h, d_ff=d_ff, seq_len=seq_len,
                        qk_norm=qk_norm, v_resid=v_resid)
        self.v_resid = v_resid
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            Block(d, h, d_ff, l, qk_norm=qk_norm, v_resid=v_resid, layer_idx=i)
            for i in range(l)
        ])
        self.norm_f = RMSNorm(d)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        hd = d // h
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward_trunk(self, idx):
        t = idx.shape[1]
        x = self.embed(idx)
        cos = self.rope_cos[:, :, :t, :].to(dtype=x.dtype)
        sin = self.rope_sin[:, :, :t, :].to(dtype=x.dtype)
        v0 = None
        for i, blk in enumerate(self.layers):
            if self.v_resid and i == 0:
                x, v0 = blk(x, cos, sin, None)
            else:
                x = blk(x, cos, sin, v0)
        return self.norm_f(x)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=256, temperature=0.0, stop_ids=(0, 6)):
        """Simple greedy/sampling generation (used for periodic training previews)."""
        self.eval()
        max_seq = self.cfg["seq_len"]
        out = idx
        for _ in range(max_new_tokens):
            inp = out[:, -max_seq:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = self.forward_trunk(inp)[:, -1, :]
                logits = F.linear(h, self.embed.weight).float()
            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            out = torch.cat((out, nxt), dim=1)
            if int(nxt.item()) in stop_ids:
                break
        self.train()
        return out


@torch.no_grad()
def eval_val_ppl(model, val_arr, device, micro_batch=8, seq_len=1024, max_batches=24):
    model.eval()
    n_seq = (len(val_arr) - 1) // seq_len
    n_b = max(1, min(n_seq // micro_batch, max_batches))
    sum_l = 0.0
    for bi in range(n_b):
        starts = [(bi * micro_batch + j) * seq_len for j in range(micro_batch)]
        xs = np.stack([val_arr[s : s + seq_len] for s in starts]).astype(np.int64)
        ys = np.stack([val_arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        x = torch.from_numpy(xs).to(device, non_blocking=True)
        y = torch.from_numpy(ys).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_trunk(x)
            loss = chunked_linear_ce(h, model.embed.weight, None, y)
        sum_l += float(loss.item())
    model.train()
    return math.exp(min(20.0, sum_l / n_b))


def make_coprime_stride(n_seq: int) -> int:
    stride = 999_983 % max(n_seq, 1)
    if stride == 0:
        stride = 1
    while n_seq > 1 and math.gcd(stride, n_seq) != 1:
        stride = (stride + 2) % n_seq
        if stride == 0:
            stride = 1
    return stride


def preview_samples(model, tok, device):
    prompts = [
        "What is 47 * 23?",
        "Alice has 15 apples and buys 4 boxes with 8 apples in each box. How many apples does she have in total?",
    ]
    print("  --- Live <think> preview ---")
    for q in prompts:
        txt = f"<|user|>{q}<|end|><|assistant|><think>\n"
        ids = torch.tensor([tok.encode(txt).ids], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=140, temperature=0.0, stop_ids=(0, 6))
        gen = tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=False)
        gen_short = gen.replace("\n", " | ")[:220]
        print(f"    Q: {q}\n    A: <think> {gen_short}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="data/math_015b/phase1_train_750m.bin")
    ap.add_argument("--phase2", default="data/math_015b/phase2_train_250m.bin")
    ap.add_argument("--val", default="data/math_015b/val_math_4m.bin")
    ap.add_argument("--tokenizer", default="data/math_015b/math_bpe_32k.json")
    ap.add_argument("--log", default="logs/tsuki_math_015b_1b.jsonl")
    ap.add_argument("--ckpt-dir", default="checkpoints/tsuki_math_015b")
    ap.add_argument("--resume", default="")
    ap.add_argument("--steps", type=int, default=30518, help="Total steps (30518 x 32768 = 1.000B tokens)")
    ap.add_argument("--phase1-steps", type=int, default=22888, help="Phase 1 stable steps (~750M tokens)")
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--muon-lr", type=float, default=0.0048)
    ap.add_argument("--muon-wd", type=float, default=0.1)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--ef", action="store_true", help="Use BF16 error-feedback instead of SR (default: SR 5 B/p)")
    ap.add_argument("--eager", action="store_true")
    args = ap.parse_args()
    run_steps = args.steps if args.stop_after is None else args.stop_after

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    p1_arr = np.memmap(args.phase1, dtype=np.uint16, mode="r")
    p2_arr = np.memmap(args.phase2, dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.val, dtype=np.uint16, mode="r")

    seq_len = args.seq_len
    micro_batch = args.mb
    toks_per_step = 32768
    assert toks_per_step % (micro_batch * seq_len) == 0
    grad_accum = toks_per_step // (micro_batch * seq_len)

    n_seq_1 = (len(p1_arr) - 1) // seq_len
    n_seq_2 = (len(p2_arr) - 1) // seq_len
    stride_1 = make_coprime_stride(n_seq_1)
    stride_2 = make_coprime_stride(n_seq_2)

    tok = None
    if Path(args.tokenizer).exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)

    model = TsukiMath015B(seq_len=seq_len).to(device).bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    n_body = n_params - model.embed.weight.numel()
    print(f"[Tsuki-Math-0.15B {'EF' if args.ef else 'SR 5B/p'}] total={n_params/1e6:.2f}M (body={n_body/1e6:.2f}M, tied embed) | "
          f"L=18 D=768 T={seq_len} mb={micro_batch}x{grad_accum} | WSD: {args.warmup}w -> {args.phase1_steps}p1 -> {args.steps}end")

    qkv_p = [b.wqkv.weight for b in model.layers]
    w13_p = [b.w13.weight for b in model.layers]
    other2d_p = [b.wo.weight for b in model.layers] + [b.w2.weight for b in model.layers]
    muon_set = set(qkv_p + w13_p + other2d_p)
    adam_decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2 and p not in muon_set]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]

    groups = [
        dict(params=qkv_p, kind="muon", chunks=3, weight_decay=args.muon_wd),
        dict(params=w13_p, kind="muon", chunks=2, weight_decay=args.muon_wd),
        dict(params=other2d_p, kind="muon", chunks=1, weight_decay=args.muon_wd),
        dict(params=adam_decay_p, kind="adam", weight_decay=0.1),
        dict(params=nodecay_p, kind="adam", weight_decay=0.0),
    ]
    opt = CompactMuon(groups, lr=args.lr, muon_lr=args.muon_lr,
                      stochastic_rounding=not args.ef, sr_seed=args.seed)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"])
        print(f"Resumed from {args.resume} at step {start_step}")

    compiled_trunk = model.forward_trunk if args.eager else torch.compile(model.forward_trunk)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)

    log_mode = "a" if args.resume and Path(args.log).exists() else "w"
    log_f = open(args.log, log_mode, encoding="utf-8")
    Path(args.log + ".config.json").write_text(json.dumps({
        **vars(args), "model_cfg": model.cfg, "params": n_params, "body_params": n_body,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
    }, indent=2), encoding="utf-8")

    def validate():
        return eval_val_ppl(model, val_arr, device, micro_batch, seq_len, max_batches=24)

    def save_ckpt(step_idx: int, tag: str):
        torch.save({"step": step_idx, "cfg": model.cfg, "model": model.state_dict(), "opt": opt.state_dict()},
                   ckpt_dir / f"{tag}.pt")
        torch.save({"step": step_idx, "cfg": model.cfg, "model": model.state_dict()},
                   ckpt_dir / f"{tag}_weights.pt")
        print(f"  [ckpt] Saved {ckpt_dir / (tag + '.pt')}")

    t0 = time.time()
    last_ppl = 0.0
    if start_step == 0:
        p0 = validate()
        last_ppl = p0
        peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0
        print(f"  step=    0 (   0.0M tok) | val_ppl={p0:8.2f} | GPU={peak_mib:.0f} MiB")
        log_f.write(json.dumps({"step": 0, "tokens": 0, "phase": 1, "elapsed_sec": 0.0, "tok_per_sec": 0.0,
                                "val_loss": math.log(max(p0, 1.0)), "val_ppl": p0, "gpu_vram_mib": round(peak_mib, 1)}) + "\n")
        log_f.flush()

    milestones = {50, 100, 200, 500, 1000, 2000, 3052, 6104, 10000, 15259, 20000,
                  args.phase1_steps, 25000, 27500, 29000, 30000, args.steps}

    for step in range(start_step + 1, run_steps + 1):
        # WSD schedule: linear warmup -> constant peak during Phase 1 -> cosine decay during Phase 2
        if step <= args.warmup:
            lr = args.lr * (step / max(args.warmup, 1))
            phase = 1
        elif step <= args.phase1_steps:
            lr = args.lr
            phase = 1
        else:
            phase = 2
            decay_steps = max(1, args.steps - args.phase1_steps)
            prog = min(1.0, (step - args.phase1_steps) / decay_steps)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

        lr_mult = lr / max(args.lr, 1e-12)
        for pg in opt.param_groups:
            pg["lr"] = lr
            if "muon_lr" in pg:
                pg["muon_lr"] = args.muon_lr * lr_mult

        if step == args.phase1_steps + 1:
            print(f"\n>>> SWITCHING TO PHASE 2 (WSD <think> Reasoning Annealing Decay, steps {step}..{args.steps}) <<<")

        arr = p1_arr if phase == 1 else p2_arr
        n_seq = n_seq_1 if phase == 1 else n_seq_2
        stride = stride_1 if phase == 1 else stride_2
        local_step = step if phase == 1 else (step - args.phase1_steps)
        seq_base = (local_step - 1) * (grad_accum * micro_batch)

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for bi in range(grad_accum):
            starts = [(((seq_base + bi * micro_batch + j) * stride + 12345) % n_seq) * seq_len for j in range(micro_batch)]
            xs = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int64)
            ys = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
            x = torch.from_numpy(xs).to(device, non_blocking=True)
            y = torch.from_numpy(ys).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = compiled_trunk(x)
                loss = chunked_linear_ce(h, model.embed.weight, None, y)
                (loss / grad_accum).backward()
            loss_acc += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tok_n = step * toks_per_step
        tok_m = tok_n / 1e6
        dt = time.time() - t0
        tps = ((step - start_step) * toks_per_step) / max(dt, 1e-3)
        peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0

        do_eval = (step in milestones) or (step % 1000 == 0) or (step == run_steps)
        do_print = step <= 5 or do_eval or (step % 250 == 0)
        if do_print:
            print(f"  [P{phase} step {step:5d}/{args.steps} | {tok_m:6.1f}M | {dt:7.1f}s | {tps/1e3:5.1f}K tok/s] "
                  f"lr={lr:.2e} loss={loss_acc:.3f} | GPU={peak_mib:.0f}MiB")
        if do_eval:
            vp = validate()
            last_ppl = vp
            print(f"  >>> VAL @ step {step:5d} ({tok_m:6.1f}M tok, {dt:7.1f}s): val_ppl={vp:7.2f}")
            log_f.write(json.dumps({"step": step, "tokens": tok_n, "phase": phase, "elapsed_sec": round(dt, 2),
                                    "tok_per_sec": round(tps, 1), "val_loss": round(math.log(max(vp, 1.0)), 5),
                                    "val_ppl": round(vp, 3), "gpu_vram_mib": round(peak_mib, 1)}) + "\n")
            log_f.flush()

        if step == args.phase1_steps:
            save_ckpt(step, "phase1_750m")
            if tok is not None:
                preview_samples(model, tok, device)
        elif step % 5000 == 0 and step < run_steps:
            save_ckpt(step, "latest")
            if tok is not None:
                preview_samples(model, tok, device)

    save_ckpt(run_steps, "final" if run_steps == args.steps else f"step{run_steps}")
    if tok is not None:
        preview_samples(model, tok, device)
    log_f.close()
    peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0
    print(f"\nDONE [Tsuki-Math-0.15B] {time.time()-t0:.1f}s | Peak GPU={peak_mib:.0f} MiB | reserved={torch.cuda.max_memory_reserved()/2**20:.0f} MiB | final_val_ppl={last_ppl:.2f}")


if __name__ == "__main__":
    main()
