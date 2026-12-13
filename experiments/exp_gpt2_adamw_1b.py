#!/usr/bin/env python3
"""
Canonical GPT-2 Small / NanoGPT Recipe AdamW Baseline (0.11B x 1.0B tokens)
for apples-to-apples head-to-head comparison against Pure-Rust O(1) V4.

Recipe (Fable-approved canonical GPT-2 small / Karpathy llm.c standard):
  - Architecture: Modern Llama-style 0.11B (V=32768, D=768, L=12, H=12, D_FF=2048,
    RoPE, SwiGLU, RMSNorm, Flash SDPA, standard N(0,0.02) + 0.02/sqrt(2L) residual init)
  - Optimizer: Fused AdamW (lr=6e-4, betas=(0.9, 0.95), wd=0.1 on 2D weights, 0 on 1D)
  - Schedule: Linear warmup 300 steps (~10M tok) -> Cosine decay to 6e-5 over total_steps
  - Grad clip: 1.0, Batch: 32,768 tok/step (micro_batch=16 x accum=4 x T=512)
  - Data: Exact same 1-epoch coprime bijection on fw_train_1b.bin + exact same
    196,608-token held-out slice of fw_val_4m.bin!
"""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def apply_rope(x, cos, sin):
    # x: [B, H, T, HD]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h, d_ff, n_layers, qk_norm=False, v_resid=False, layer_idx=0):
        super().__init__()
        self.h = h
        self.hd = d // h
        self.qk_norm = qk_norm
        self.v_resid = v_resid
        self.layer_idx = layer_idx
        self.n1 = RMSNorm(d)
        self.wqkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w13 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        if v_resid and layer_idx > 0:
            self.v_lam = nn.Parameter(torch.tensor(0.0))
        # Canonical GPT-2 residual init scaling: 0.02 / sqrt(2 * L)
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        nn.init.normal_(self.wqkv.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.wo.weight, mean=0.0, std=res_std)
        nn.init.normal_(self.w13.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w2.weight, mean=0.0, std=res_std)

    def forward(self, x, cos, sin, v0=None):
        b, t, d = x.shape
        hn = self.n1(x)
        q, k, v = self.wqkv(hn).chunk(3, dim=-1)
        q = q.view(b, t, self.h, self.hd).transpose(1, 2)
        k = k.view(b, t, self.h, self.hd).transpose(1, 2)
        v = v.view(b, t, self.h, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.qk_norm:
            q = F.rms_norm(q, (self.hd,))
            k = F.rms_norm(k, (self.hd,))
        v_out = v
        if self.v_resid and v0 is not None:
            lam = torch.sigmoid(self.v_lam).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.wo(a)

        h2 = self.n2(x)
        g, u = self.w13(h2).chunk(2, dim=-1)
        x = x + self.w2(F.silu(g) * u)
        if self.v_resid and v0 is None:
            return x, v_out
        return x


class Canonical01B(nn.Module):
    def __init__(self, vocab=32768, d=768, l=12, h=12, d_ff=2048, seq_len=512,
                 qk_norm=False, v_resid=False, mtp=False):
        super().__init__()
        self.v_resid = v_resid
        self.mtp = mtp
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            Block(d, h, d_ff, l, qk_norm=qk_norm, v_resid=v_resid, layer_idx=i)
            for i in range(l)
        ])
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=True)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lm_head.bias)

        if mtp:
            self.mtp_n_h = RMSNorm(d)
            self.mtp_n_e = RMSNorm(d)
            self.mtp_proj = nn.Linear(2 * d, d, bias=False)
            nn.init.normal_(self.mtp_proj.weight, mean=0.0, std=0.02)
            self.mtp_blk = Block(d, h, d_ff, l, qk_norm=qk_norm, v_resid=False)
            self.mtp_norm = RMSNorm(d)

        hd = d // h
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward_trunk(self, idx):
        x = self.embed(idx)
        cos = self.rope_cos.to(dtype=x.dtype)
        sin = self.rope_sin.to(dtype=x.dtype)
        v0 = None
        for i, blk in enumerate(self.layers):
            if self.v_resid and i == 0:
                x, v0 = blk(x, cos, sin, None)
            else:
                x = blk(x, cos, sin, v0)
        return self.norm_f(x)

    def forward_mtp(self, h, y):
        h_in = self.mtp_n_h(h[:, :-1])
        e_in = self.mtp_n_e(self.embed(y[:, :-1]))
        x = self.mtp_proj(torch.cat((h_in, e_in), dim=-1))
        cos = self.rope_cos[:, :, :-1, :].to(dtype=x.dtype)
        sin = self.rope_sin[:, :, :-1, :].to(dtype=x.dtype)
        x = self.mtp_blk(x, cos, sin)
        return self.mtp_norm(x)

    def forward(self, idx, targets=None):
        x = self.forward_trunk(idx)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


@torch.no_grad()
def eval_val_ppl(model, val_arr, device, micro_batch=16, seq_len=512, max_batches=24, chunk_ce=False):
    model.eval()
    n_seq = (len(val_arr) - 1) // seq_len
    n_b = max(1, min(n_seq // micro_batch, max_batches))
    sum_l = 0.0
    if chunk_ce:
        from compact_muon import chunked_linear_ce
    for bi in range(n_b):
        starts = [(bi * micro_batch + j) * seq_len for j in range(micro_batch)]
        xs = np.stack([val_arr[s : s + seq_len] for s in starts]).astype(np.int64)
        ys = np.stack([val_arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        x = torch.from_numpy(xs).to(device, non_blocking=True)
        y = torch.from_numpy(ys).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if chunk_ce:
                h = model.forward_trunk(x)
                loss = chunked_linear_ce(h, model.lm_head.weight, model.lm_head.bias, y)
            else:
                _, loss = model(x, y)
        sum_l += float(loss.item())
    model.train()
    return math.exp(min(20.0, sum_l / n_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--steps", type=int, default=30518)
    ap.add_argument("--stop-after", type=int, help="Stop early without changing the learning-rate schedule")
    ap.add_argument("--log", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--optimizer", choices=["adamw", "compact", "compact-nag", "compact-muon"], default="adamw")
    ap.add_argument("--muon-lr", type=float, default=None, help="Peak LR for 2D Muon weights (default: 4x --lr)")
    ap.add_argument("--muon-wd", type=float, default=0.1, help="Weight decay for 2D Muon weights")
    ap.add_argument("--muon-beta", type=float, default=0.95, help="Momentum beta for 2D Muon weights")
    ap.add_argument("--sr", action="store_true", help="CompactMuon only: unbiased BF16 stochastic rounding (drops E buffer)")
    ap.add_argument("--zero-g", action="store_true", help="CompactMuon only: fuse microbatch grads into momentum & free p.grad immediately (3.0 B/p)")
    ap.add_argument("--m-bits", type=int, choices=[4, 8], default=8, help="CompactMuon momentum precision (8=3.02 B/p, 4=2.53 B/p with --zero-g)")
    ap.add_argument("--m-det", action="store_true", help="Use deterministic rounding instead of SR for quantized momentum updates")
    ap.add_argument("--chunk-ce", action="store_true", help="Compute lm_head + CE in 2048-token chunks to cut logits VRAM")
    ap.add_argument("--qk-norm", action="store_true", help="Apply parameter-free RMSNorm to Q and K before attention")
    ap.add_argument("--v-resid", action="store_true", help="Mix layer-0 values into deeper layers (ResFormer value residuals)")
    ap.add_argument("--mtp", action="store_true", help="DeepSeek-V3 style t+2 Multi-Token Prediction auxiliary head")
    ap.add_argument("--mtp-weight", type=float, default=0.3, help="Loss weight for MTP t+2 head")
    ap.add_argument("--size", choices=["135m", "1b"], default="135m")
    ap.add_argument("--mb", type=int, choices=[1, 2, 4, 8, 16])
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--allocator-gib", type=float, help="Limit the PyTorch CUDA allocator, excluding driver and external allocations")
    ap.add_argument("--split-qkv", action="store_true", help="Compact only. Scale Q/K by 0.625 and V by 1.5")
    args = ap.parse_args()
    if args.split_qkv and args.optimizer == "adamw":
        ap.error("--split-qkv requires a compact optimizer")
    run_steps = args.steps if args.stop_after is None else args.stop_after
    if not 1 <= run_steps <= args.steps:
        ap.error("run length must be between 1 and --steps")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    if args.allocator_gib is not None:
        fraction = args.allocator_gib * 2**30 / torch.cuda.get_device_properties(device).total_memory
        if not 0 < fraction <= 1:
            ap.error("--allocator-gib must be positive and fit on the GPU")
        torch.cuda.set_per_process_memory_fraction(fraction, torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)

    train_arr = np.memmap(args.train, dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.val, dtype=np.uint16, mode="r")
    seq_len = 512
    micro_batch = args.mb or (2 if args.size == "1b" else 16)
    grad_accum = 64 // micro_batch
    toks_per_step = micro_batch * grad_accum * seq_len
    n_seq = (len(train_arr) - 1) // seq_len

    # Exact same coprime bijection as Rust V4 -> identical 1-epoch unique sequences!
    stride = 999_983 % max(n_seq, 1)
    if stride == 0:
        stride = 1
    while n_seq > 1 and math.gcd(stride, n_seq) != 1:
        stride = (stride + 2) % n_seq
        if stride == 0:
            stride = 1

    shape = dict(d=2048, l=20, h=32, d_ff=5632) if args.size == "1b" else {}
    model = Canonical01B(**shape, qk_norm=args.qk_norm, v_resid=args.v_resid, mtp=args.mtp).to(device)
    if args.optimizer != "adamw":
        model.bfloat16()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.optimizer}] {n_params/1e6:.2f}M params | mb={micro_batch} lr={args.lr} warmup={args.warmup} steps={args.steps}")

    # Canonical GPT-2 weight decay split (0.1 on >=2D weights, 0.0 on 1D norms/biases)
    decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups = [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}]
    if args.split_qkv:
        packed = [b.wqkv.weight for b in model.layers]
        packed_set = set(packed)
        decay_p[:] = [p for p in decay_p if p not in packed_set]
        groups.append(dict(params=packed, weight_decay=.1, split_qkv=True))
    muon_lr_peak = args.muon_lr if args.muon_lr is not None else 4.0 * args.lr
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    elif args.optimizer == "compact-muon":
        from compact_muon import CompactMuon
        blocks = list(model.layers) + ([model.mtp_blk] if args.mtp else [])
        qkv_p = [b.wqkv.weight for b in blocks]
        w13_p = [b.w13.weight for b in blocks]
        other2d_p = [b.wo.weight for b in blocks] + [b.w2.weight for b in blocks]
        if args.mtp:
            other2d_p.append(model.mtp_proj.weight)
        muon_set = set(qkv_p + w13_p + other2d_p)
        adam_decay_p = [p for p in decay_p if p not in muon_set]
        muon_groups = [
            dict(params=qkv_p, kind="muon", chunks=3, weight_decay=args.muon_wd),
            dict(params=w13_p, kind="muon", chunks=2, weight_decay=args.muon_wd),
            dict(params=other2d_p, kind="muon", chunks=1, weight_decay=args.muon_wd),
            dict(params=adam_decay_p, kind="adam", weight_decay=0.1),
            dict(params=nodecay_p, kind="adam", weight_decay=0.0),
        ]
        opt = CompactMuon(muon_groups, lr=args.lr, muon_lr=muon_lr_peak,
                          momentum=args.muon_beta,
                          stochastic_rounding=args.sr, sr_seed=args.seed,
                          momentum_bits=args.m_bits, zero_grad_accum=args.zero_g,
                          momentum_sr=not args.m_det)
    else:
        from compact_adam import CompactAdam
        opt = CompactAdam(groups, args.lr, lookahead=args.optimizer == "compact-nag")

    if args.chunk_ce or args.mtp:
        from compact_muon import chunked_linear_ce
        compiled_trunk = model.forward_trunk if args.eager else torch.compile(model.forward_trunk)
        compiled_mtp = (model.forward_mtp if args.eager else torch.compile(model.forward_mtp)) if args.mtp else None
        compiled = None
    else:
        compiled = model if args.eager else torch.compile(model)
        compiled_trunk = None
        compiled_mtp = None
    def validate():
        return eval_val_ppl(model, val_arr, device, micro_batch, seq_len, 384 // micro_batch, chunk_ce=args.chunk_ce or args.mtp)

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log_f = open(args.log, "w", encoding="utf-8")
    Path(args.log + ".config.json").write_text(json.dumps({
        **vars(args), "params": n_params, "micro_batch": micro_batch,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device),
    }, indent=2), encoding="utf-8")

    milestones = {25, 50, 100, 200, 400, 600, 800, 1000, 1200, 1221, 3052, 6104, 12207, 15259}

    t0 = time.time()
    p0 = validate()
    peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0
    print(f"  step=    0 (  0.0M tok) | val_ppl={p0:8.2f} | GPU={peak_mib:.0f} MiB")
    log_f.write(json.dumps({"step": 0, "tokens": 0, "elapsed_sec": 0.0, "tok_per_sec": 0.0, "val_loss": math.log(max(p0, 1.0)), "val_ppl": p0, "gpu_vram_mib": round(peak_mib, 1)}) + "\n")
    log_f.flush()

    last_ppl = p0
    for step in range(1, run_steps + 1):
        # Warmup + Cosine LR schedule
        if step <= args.warmup:
            lr = args.lr * (step / max(args.warmup, 1))
        else:
            prog = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        lr_mult = lr / max(args.lr, 1e-12)
        for pg in opt.param_groups:
            pg["lr"] = lr
            if "muon_lr" in pg:
                pg["muon_lr"] = muon_lr_peak * lr_mult

        opt.zero_grad(set_to_none=True)
        seq_base = (step - 1) * (grad_accum * micro_batch)
        loss_acc = 0.0
        for bi in range(grad_accum):
            starts = [(((seq_base + bi * micro_batch + j) * stride + 12345) % n_seq) * seq_len for j in range(micro_batch)]
            xs = np.stack([train_arr[s : s + seq_len] for s in starts]).astype(np.int64)
            ys = np.stack([train_arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
            x = torch.from_numpy(xs).to(device, non_blocking=True)
            y = torch.from_numpy(ys).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if args.chunk_ce or args.mtp:
                    h = compiled_trunk(x)
                    loss = chunked_linear_ce(h, model.lm_head.weight, model.lm_head.bias, y)
                    total_loss = loss
                    if args.mtp:
                        h2 = compiled_mtp(h, y)
                        loss2 = chunked_linear_ce(h2, model.lm_head.weight, model.lm_head.bias, y[:, 1:])
                        total_loss = loss + args.mtp_weight * loss2
                    (total_loss / grad_accum).backward()
                else:
                    _, loss = compiled(x, y)
                    (loss / grad_accum).backward()
            loss_acc += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tok_n = step * toks_per_step
        tok_m = tok_n / 1e6
        dt = time.time() - t0
        tps = tok_n / max(dt, 1e-3)
        peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0

        do_eval = (step in milestones) or (args.steps <= 2000 and step % 100 == 0) or (args.steps > 2000 and step % 500 == 0) or (step == run_steps)
        do_print = step <= 5 or do_eval or (args.steps <= 2000 and step % 25 == 0) or (args.steps > 2000 and step % 250 == 0)
        if do_print:
            print(f"  [step {step:5d}/{args.steps} | {tok_m:6.1f}M | {dt:7.1f}s | {tps/1e3:5.1f}K tok/s] lr={lr:.2e} loss={loss_acc:.3f} | GPU={peak_mib:.0f}MiB")
        if do_eval:
            vp = validate()
            last_ppl = vp
            print(f"  >>> VAL @ step {step:5d} ({tok_m:6.1f}M tok, {dt:7.1f}s): val_ppl={vp:7.2f}")
            log_f.write(json.dumps({"step": step, "tokens": tok_n, "elapsed_sec": round(dt, 2), "tok_per_sec": round(tps, 1), "val_loss": round(math.log(max(vp, 1.0)), 5), "val_ppl": round(vp, 3), "gpu_vram_mib": round(peak_mib, 1)}) + "\n")
            log_f.flush()
        if args.ckpt and args.steps > 2000 and step in (1221, 12207, 15259, args.steps):
            Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
            tag = {1221: "40m", 12207: "400m", 15259: "500m"}.get(step, "final")
            out_p = Path(args.ckpt).with_name(f"{Path(args.ckpt).stem}_{tag}.pt")
            torch.save(model.state_dict(), out_p)
            print(f"Saved {args.optimizer} checkpoint -> {out_p}")

    log_f.close()
    peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0
    if hasattr(opt, "state_bytes_breakdown"):
        bd = opt.state_bytes_breakdown()
        print(f"  [Memory Breakdown] Muon={bd['muon_bytes_per_param']:.3f} B/p ({bd['muon_params']/1e6:.2f}M) | "
              f"persistent_grad={bd['grad_bytes']/1048576:.1f} MiB | muon_opt={bd['muon_opt_bytes']/1048576:.1f} MiB | "
              f"adam_opt={bd['adam_opt_bytes']/1048576:.1f} MiB")
    print(f"\nDONE [{args.optimizer} {args.size}] {time.time()-t0:.1f}s | Peak GPU={peak_mib:.0f} MiB | reserved={torch.cuda.max_memory_reserved()/2**20:.0f} MiB | final_val_ppl={last_ppl:.2f}")


if __name__ == "__main__":
    main()
