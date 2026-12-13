"""Fused BF16 moments and compensated weights for dense CUDA training."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update(P, G, M, V, E, N, lr, decay, inv_m, inv_v,
            LOOKAHEAD: tl.constexpr, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    w = tl.load(P + i, mask, 0.).to(tl.float32)
    e = tl.load(E + i, mask, 0.).to(tl.float32)
    g = tl.load(G + i, mask, 0.).to(tl.float32)
    m = 0.9 * tl.load(M + i, mask, 0.).to(tl.float32) + 0.1 * g
    v = 0.95 * tl.load(V + i, mask, 0.).to(tl.float32) + 0.05 * g * g
    tl.store(M + i, m, mask)
    tl.store(V + i, v, mask)
    if LOOKAHEAD:
        m = 0.9 * m + 0.1 * g
    direction = m * inv_m / (tl.sqrt(v * inv_v) + 1.e-8)
    if SPLIT:
        # Packed [Q; K; V]. Damp both factors of the attention logits,
        # allow a larger step on the linear content path.
        direction *= tl.where(i < 2 * (N // 3), 0.625, 1.5)
    # Carry the part of the update lost when rounding the visible weight.
    delta = e - lr * (direction + decay * (w + e))
    rounded = (w + delta).to(tl.bfloat16)
    tl.store(P + i, rounded, mask)
    tl.store(E + i, delta - (rounded.to(tl.float32) - w), mask)


class CompactAdam(torch.optim.Optimizer):
    """Fixed betas (0.9, 0.95). Each parameter owns three BF16 state tensors."""
    def __init__(self, groups, lr, lookahead=True):
        super().__init__(groups, dict(lr=lr, weight_decay=0., lookahead=lookahead))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            ahead = group["lookahead"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not (p.is_cuda and p.dtype == torch.bfloat16 and p.is_contiguous()
                        and p.grad.is_contiguous()):
                    raise ValueError("expected contiguous CUDA BF16 parameters and gradients")
                state = self.state[p]
                if not state:
                    state.update(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p),
                                 error=torch.zeros_like(p))
                state["step"] += 1
                t = state["step"]
                with torch.cuda.device(p.device):
                    _update[(triton.cdiv(p.numel(), 1024),)](
                        p, p.grad, state["m"], state["v"], state["error"], p.numel(),
                        group["lr"], float(group["weight_decay"]),
                        1 / (1 - .9 ** (t + int(ahead))), 1 / (1 - .95 ** t),
                        ahead, group.get("split_qkv", False), 1024)
