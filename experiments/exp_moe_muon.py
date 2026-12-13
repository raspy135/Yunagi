#!/usr/bin/env python3
"""Stage 2C: Fine-Grained 1/10-Active MoE + Shared Expert + DeepSeek-V3 Aux-Loss-Free Balancing
with 8-bit CompactMuon SR (5 B/param) and Single-Pass Chunked Linear-CE.

Matched active parameters (~135.3M) to Canonical01B on the exact same FineWeb stream and seed:
  - D=768, L=12, H=12, QK-Norm + Value Residuals
  - FFN: 1 Shared SwiGLU (d_shared=512) + 30 Fine-Grained Routed SwiGLU (d_exp=512, top-3 = 1/10 active!)
  - Active FFN width = 512 + 3*512 = 2048 (identical to Canonical01B)
  - Total params = 517.5M (135.3M active) — mini-replica of 10B-A1B!
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_gpt2_adamw_1b import RMSNorm, apply_rope
from compact_muon import CompactMuon, chunked_linear_ce

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


class FineGrainedMoEFFN(nn.Module):
    def __init__(self, d, d_shared, d_exp, n_experts, top_k, n_layers):
        super().__init__()
        self.d = d
        self.n_experts = n_experts
        self.top_k = top_k
        res_std = 0.02 / math.sqrt(2.0 * n_layers)

        # Always-on shared expert
        self.sh_w13 = nn.Linear(d, 2 * d_shared, bias=False)
        self.sh_w2 = nn.Linear(d_shared, d, bias=False)
        nn.init.normal_(self.sh_w13.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.sh_w2.weight, mean=0.0, std=res_std)

        # Router + DeepSeek-V3 aux-loss-free balancing bias
        self.router = nn.Linear(d, n_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.register_buffer("expert_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.register_buffer("step_counts", torch.zeros(n_experts, dtype=torch.float32), persistent=False)

        # Packed 3D routed expert weights: up=[E, 2*d_exp, D], down=[E, D, d_exp]
        self.up = nn.Parameter(torch.empty(n_experts, 2 * d_exp, d))
        self.down = nn.Parameter(torch.empty(n_experts, d, d_exp))
        nn.init.normal_(self.up, mean=0.0, std=0.02)
        nn.init.normal_(self.down, mean=0.0, std=res_std)

    def forward(self, x):
        # x: [B, T, D]
        b, t, d = x.shape
        # Shared expert path
        sg, su = self.sh_w13(x).chunk(2, dim=-1)
        out = self.sh_w2(F.silu(sg) * su)

        # Routed fine-grained experts (sigmoid routing + DeepSeek-V3 bias for selection only)
        flat = x.reshape(-1, d)
        n_tok = flat.shape[0]
        logits = F.linear(flat.float(), self.router.weight.float())
        scores = torch.sigmoid(logits)
        _, topk_idx = (scores + self.expert_bias).topk(self.top_k, dim=-1)
        gates = scores.gather(-1, topk_idx)
        gates = (gates / (gates.sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

        # Dispatch all (n_tok * top_k) assignments sorted by expert id
        flat_idx = topk_idx.reshape(-1)
        flat_gates = gates.reshape(-1)
        tok_ids = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)

        counts = torch.bincount(flat_idx, minlength=self.n_experts)
        if self.training:
            self.step_counts.add_(counts.float())
        offs = counts.cumsum(0, dtype=torch.int32)
        order = torch.argsort(flat_idx, stable=False)
        sorted_toks = tok_ids[order]
        sorted_gates = flat_gates[order]

        z_in = flat[sorted_toks].to(torch.bfloat16)
        gu = F.grouped_mm(z_in, self.up.to(torch.bfloat16).mT, offs=offs)
        g, u = gu.chunk(2, dim=-1)
        y_exp = F.grouped_mm(F.silu(g) * u, self.down.to(torch.bfloat16).mT, offs=offs)
        y_exp = y_exp * sorted_gates.unsqueeze(-1)

        routed = torch.zeros(n_tok, d, device=x.device, dtype=y_exp.dtype)
        routed.index_add_(0, sorted_toks, y_exp)
        return out + routed.view(b, t, d)


class MoEBlock(nn.Module):
    def __init__(self, d, h, d_shared, d_exp, n_experts, top_k, n_layers, layer_idx=0):
        super().__init__()
        self.h = h
        self.hd = d // h
        self.layer_idx = layer_idx
        self.n1 = RMSNorm(d)
        self.wqkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        if layer_idx > 0:
            self.v_lam = nn.Parameter(torch.tensor(0.0))
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        nn.init.normal_(self.wqkv.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.wo.weight, mean=0.0, std=res_std)

        self.n2 = RMSNorm(d)
        self.ffn = FineGrainedMoEFFN(d, d_shared, d_exp, n_experts, top_k, n_layers)

    def forward(self, x, cos, sin, v0=None):
        b, t, d = x.shape
        hn = self.n1(x)
        q, k, v = self.wqkv(hn).chunk(3, dim=-1)
        q = q.view(b, t, self.h, self.hd).transpose(1, 2)
        k = k.view(b, t, self.h, self.hd).transpose(1, 2)
        v = v.view(b, t, self.h, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        q = F.rms_norm(q, (self.hd,))
        k = F.rms_norm(k, (self.hd,))
        v_out = v
        if v0 is not None:
            lam = torch.sigmoid(self.v_lam).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.wo(a)
        x = x + self.ffn(self.n2(x))
        if v0 is None:
            return x, v_out
        return x


class FineGrainedMoE01B(nn.Module):
    def __init__(self, vocab=32768, d=768, l=12, h=12, d_shared=512, d_exp=512,
                 n_experts=30, top_k=3, seq_len=512):
        super().__init__()
        self.n_experts = n_experts
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            MoEBlock(d, h, d_shared, d_exp, n_experts, top_k, l, layer_idx=i)
            for i in range(l)
        ])
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=True)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lm_head.bias)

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
            if i == 0:
                x, v0 = blk(x, cos, sin, None)
            else:
                x = blk(x, cos, sin, v0)
        return self.norm_f(x)

    @torch.no_grad()
    def update_router_bias(self, gamma=0.002):
        max_imb = 1.0
        for blk in self.layers:
            c = blk.ffn.step_counts
            mean_c = c.mean().clamp_min(1.0)
            imb = (c.max() / mean_c).item()
            if imb > max_imb:
                max_imb = imb
            blk.ffn.expert_bias.add_(gamma * torch.sign(mean_c - c))
            blk.ffn.expert_bias.sub_(blk.ffn.expert_bias.mean())
            c.zero_()
        return max_imb


@torch.no_grad()
def eval_val_ppl(model, val_arr, device, micro_batch=16, seq_len=512, max_batches=24):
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
            loss = chunked_linear_ce(h, model.lm_head.weight, model.lm_head.bias, y)
        sum_l += float(loss.item())
    model.train()
    return math.exp(min(20.0, sum_l / n_b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--steps", type=int, default=1221)
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--log", required=True)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--muon-lr", type=float, default=0.0048)
    ap.add_argument("--muon-wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--n-experts", type=int, default=30)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--d-exp", type=int, default=512)
    ap.add_argument("--d-shared", type=int, default=512)
    ap.add_argument("--bias-gamma", type=float, default=0.002)
    ap.add_argument("--sr", action="store_true")
    ap.add_argument("--mb", type=int, default=16)
    ap.add_argument("--eager", action="store_true")
    args = ap.parse_args()
    run_steps = args.steps if args.stop_after is None else args.stop_after

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    train_arr = np.memmap(args.train, dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.val, dtype=np.uint16, mode="r")
    seq_len = 512
    micro_batch = args.mb
    grad_accum = 64 // micro_batch
    toks_per_step = micro_batch * grad_accum * seq_len
    n_seq = (len(train_arr) - 1) // seq_len

    stride = 999_983 % max(n_seq, 1)
    if stride == 0:
        stride = 1
    while n_seq > 1 and math.gcd(stride, n_seq) != 1:
        stride = (stride + 2) % n_seq
        if stride == 0:
            stride = 1

    model = FineGrainedMoE01B(
        d_shared=args.d_shared, d_exp=args.d_exp,
        n_experts=args.n_experts, top_k=args.top_k, seq_len=seq_len,
    ).to(device).bfloat16()
    n_total = sum(p.numel() for p in model.parameters())
    n_routed = sum(b.ffn.up.numel() + b.ffn.down.numel() for b in model.layers)
    n_active = n_total - n_routed + int(n_routed * args.top_k / args.n_experts)
    print(f"[moe-muon {'SR' if args.sr else 'EF'}] total={n_total/1e6:.2f}M active={n_active/1e6:.2f}M "
          f"(E={args.n_experts}, top{args.top_k}, shared={args.d_shared}) | mb={micro_batch} lr={args.lr} muon_lr={args.muon_lr}")

    qkv_p = [b.wqkv.weight for b in model.layers]
    sh13_p = [b.ffn.sh_w13.weight for b in model.layers]
    other2d_p = [b.wo.weight for b in model.layers] + [b.ffn.sh_w2.weight for b in model.layers]
    exp_up_p = [b.ffn.up for b in model.layers]
    exp_dn_p = [b.ffn.down for b in model.layers]
    muon_set = set(qkv_p + sh13_p + other2d_p + exp_up_p + exp_dn_p)
    adam_decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2 and p not in muon_set]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]

    groups = [
        dict(params=qkv_p, kind="muon", chunks=3, weight_decay=args.muon_wd),
        dict(params=sh13_p, kind="muon", chunks=2, weight_decay=args.muon_wd),
        dict(params=other2d_p, kind="muon", chunks=1, weight_decay=args.muon_wd),
        dict(params=exp_up_p, kind="muon", chunks=2 * args.n_experts, weight_decay=args.muon_wd),
        dict(params=exp_dn_p, kind="muon", chunks=args.n_experts, weight_decay=args.muon_wd),
        dict(params=adam_decay_p, kind="adam", weight_decay=0.1),
        dict(params=nodecay_p, kind="adam", weight_decay=0.0),
    ]
    opt = CompactMuon(groups, lr=args.lr, muon_lr=args.muon_lr,
                      stochastic_rounding=args.sr, sr_seed=args.seed)

    # Note: grouped_mm with dynamic offs runs cleanly eager; compile attention/shared ops inside block if desired.
    trunk_fn = model.forward_trunk if args.eager else torch.compile(model.forward_trunk)

    def validate():
        return eval_val_ppl(model, val_arr, device, micro_batch, seq_len, 384 // micro_batch)

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log_f = open(args.log, "w", encoding="utf-8")
    Path(args.log + ".config.json").write_text(json.dumps({
        **vars(args), "total_params": n_total, "active_params": n_active,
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
        if step <= args.warmup:
            lr = args.lr * (step / max(args.warmup, 1))
        else:
            prog = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        lr_mult = lr / max(args.lr, 1e-12)
        for pg in opt.param_groups:
            pg["lr"] = lr
            if "muon_lr" in pg:
                pg["muon_lr"] = args.muon_lr * lr_mult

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
                h = trunk_fn(x)
                loss = chunked_linear_ce(h, model.lm_head.weight, model.lm_head.bias, y)
                (loss / grad_accum).backward()
            loss_acc += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        max_imb = model.update_router_bias(args.bias_gamma)

        tok_n = step * toks_per_step
        tok_m = tok_n / 1e6
        dt = time.time() - t0
        tps = tok_n / max(dt, 1e-3)
        peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0

        do_eval = (step in milestones) or (args.steps <= 2000 and step % 100 == 0) or (args.steps > 2000 and step % 500 == 0) or (step == run_steps)
        do_print = step <= 5 or do_eval or (args.steps <= 2000 and step % 25 == 0) or (args.steps > 2000 and step % 250 == 0)
        if do_print:
            print(f"  [step {step:5d}/{args.steps} | {tok_m:6.1f}M | {dt:7.1f}s | {tps/1e3:5.1f}K tok/s] lr={lr:.2e} loss={loss_acc:.3f} imb={max_imb:.2f} | GPU={peak_mib:.0f}MiB")
        if do_eval:
            vp = validate()
            last_ppl = vp
            print(f"  >>> VAL @ step {step:5d} ({tok_m:6.1f}M tok, {dt:7.1f}s): val_ppl={vp:7.2f}")
            log_f.write(json.dumps({"step": step, "tokens": tok_n, "elapsed_sec": round(dt, 2), "tok_per_sec": round(tps, 1), "val_loss": round(math.log(max(vp, 1.0)), 5), "val_ppl": round(vp, 3), "gpu_vram_mib": round(peak_mib, 1), "max_imb": round(max_imb, 3)}) + "\n")
            log_f.flush()

    log_f.close()
    peak_mib = torch.cuda.max_memory_allocated(device) / 1048576.0
    print(f"\nDONE [moe-muon] {time.time()-t0:.1f}s | Peak GPU={peak_mib:.0f} MiB | reserved={torch.cuda.max_memory_reserved()/2**20:.0f} MiB | final_val_ppl={last_ppl:.2f}")


if __name__ == "__main__":
    main()
