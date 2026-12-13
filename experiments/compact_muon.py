"""CompactMuon: Ultra-low-VRAM Muon (2D/3D matrices) + Compact-NAG (embed/head/1D) + Chunked Linear-CE.

Static VRAM footprint on 2D/3D Muon weights (90-99% of large dense & MoE models):
  - EF mode  (sr=False, zero_grad_accum=False, m_bits=8): ~7.0 B/param (BF16 P + BF16 G + BF16 E + int8 M)
  - SR mode  (sr=True,  zero_grad_accum=False, m_bits=8): ~5.0 B/param (BF16 P + BF16 G + int8 M)
  - #3A mode (sr=True,  zero_grad_accum=True,  m_bits=8): ~3.02 B/param (BF16 P + zero G + int8 M, 2.0x vs 8-bit AdamW)
  - #3B mode (sr=True,  zero_grad_accum=True,  m_bits=4): ~2.53 B/param (BF16 P + zero G + packed 4-bit M, 2.37x vs 8-bit AdamW)
"""
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from compact_adam import _update as _compact_adam_update


@triton.jit
def _f32_to_bf16_sr(x, seed, idx):
    """Unbiased IEEE-754 FP32 -> BF16 stochastic rounding using Triton Philox RNG."""
    bits = x.to(tl.uint32, bitcast=True)
    r = tl.randint(seed, idx).to(tl.uint32) & 0xFFFF
    is_finite = (bits & 0x7F800000) != 0x7F800000
    rounded_bits = tl.where(is_finite, (bits + r) & 0xFFFF0000, bits)
    return rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit
def _rand_u01(seed, idx):
    """Uniform [0, 1) float32 from Triton Philox RNG."""
    r = tl.randint(seed, idx).to(tl.uint32) & 0xFFFFFF
    return r.to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _q4_code(k):
    """Symmetric p=1.5 companded 16-level codebook mapping k in {0..15} -> [-1, 1]."""
    s = (k - 7.5) * (1.0 / 7.5)
    return s * tl.sqrt(tl.abs(s))


@triton.jit
def _q4_quant_elem(xn, seed, idx, USE_SR: tl.constexpr):
    """Quantize xn in [-1, 1] to 4-bit code k in {0..15} with exact unbiased SR (or nearest)."""
    ax = tl.abs(xn)
    # Inverse of s * sqrt(|s|) = sign(s) * |s|^(3/2) is sign(x) * |x|^(2/3)
    inv_a = tl.where(ax > 0.0, tl.exp2(tl.log2(tl.maximum(ax, 1e-12)) * (2.0 / 3.0)), 0.0)
    s_est = tl.where(xn < 0.0, -inv_a, inv_a)
    z = 7.5 + 7.5 * s_est
    k_lo = tl.minimum(tl.maximum(tl.floor(z), 0.0), 14.0)
    k_hi = k_lo + 1.0
    q_lo = _q4_code(k_lo)
    q_hi = _q4_code(k_hi)
    p_hi = (xn - q_lo) / tl.maximum(q_hi - q_lo, 1e-12)
    if USE_SR:
        u = _rand_u01(seed, idx)
        return tl.where(u < p_hi, k_hi, k_lo)
    return tl.where(p_hi >= 0.5, k_hi, k_lo)


@triton.jit
def _muon_momentum_q8(G, M_Q, M_S, OUT, N, beta, NESTEROV: tl.constexpr, BLOCK: tl.constexpr):
    """Update blockwise int8 EMA momentum and write BF16 (Nesterov) matrix to OUT."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N

    scale = tl.load(M_S + pid).to(tl.float32)
    m_old = tl.load(M_Q + idx, mask, 0).to(tl.float32) * scale
    g = tl.load(G + idx, mask, 0.0).to(tl.float32)

    m_new = beta * m_old + (1.0 - beta) * g
    m_masked = tl.where(mask, m_new, 0.0)
    amax = tl.max(tl.abs(m_masked), axis=0)
    new_scale = tl.maximum(amax / 127.0, 1e-12)
    q = tl.minimum(tl.maximum(tl.floor(m_new / new_scale + 0.5), -127.0), 127.0).to(tl.int8)

    tl.store(M_Q + idx, q, mask)
    tl.store(M_S + pid, new_scale.to(tl.bfloat16))

    u = beta * m_new + (1.0 - beta) * g if NESTEROV else m_new
    tl.store(OUT + idx, u.to(tl.bfloat16), mask)


@triton.jit
def _muon_accum_q8(G, M_Q, M_S, N, beta, seed, IS_FIRST: tl.constexpr, USE_SR: tl.constexpr, BLOCK: tl.constexpr):
    """Fold a microbatch gradient directly into blockwise int8 momentum (zero persistent G buffer)."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N

    scale = tl.load(M_S + pid).to(tl.float32)
    m_old = tl.load(M_Q + idx, mask, 0).to(tl.float32) * scale
    g = tl.load(G + idx, mask, 0.0).to(tl.float32)

    if IS_FIRST:
        m_new = beta * m_old + (1.0 - beta) * g
    else:
        m_new = m_old + (1.0 - beta) * g

    m_masked = tl.where(mask, m_new, 0.0)
    amax = tl.max(tl.abs(m_masked), axis=0)
    new_scale = tl.maximum(amax / 127.0, 1e-12)
    y = m_new / new_scale
    if USE_SR:
        u = _rand_u01(seed, idx)
        q = tl.minimum(tl.maximum(tl.floor(y + u), -127.0), 127.0).to(tl.int8)
    else:
        q = tl.minimum(tl.maximum(tl.floor(y + 0.5), -127.0), 127.0).to(tl.int8)

    tl.store(M_Q + idx, q, mask)
    tl.store(M_S + pid, new_scale.to(tl.bfloat16))


@triton.jit
def _muon_dequant_q8(M_Q, M_S, OUT, N, BLOCK: tl.constexpr):
    """Dequantize blockwise int8 momentum to BF16 scratch buffer for Newton-Schulz."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    scale = tl.load(M_S + pid).to(tl.float32)
    m = tl.load(M_Q + idx, mask, 0).to(tl.float32) * scale
    tl.store(OUT + idx, m.to(tl.bfloat16), mask)


@triton.jit
def _muon_accum_q4(G, M_Q4, M_S, N, beta, seed, IS_FIRST: tl.constexpr, USE_SR: tl.constexpr,
                   HALF_BLOCK: tl.constexpr):
    """Fold a microbatch gradient directly into packed 4-bit (2 nibbles/byte) momentum (2.53 B/p total)."""
    pid = tl.program_id(0)
    pair = pid * HALF_BLOCK + tl.arange(0, HALF_BLOCK)
    idx0 = pair * 2
    idx1 = idx0 + 1
    mask0 = idx0 < N
    mask1 = idx1 < N
    mask_pair = mask0

    scale = tl.load(M_S + pid).to(tl.float32)
    packed_old = tl.load(M_Q4 + pair, mask_pair, 0).to(tl.uint32)
    k0_old = (packed_old & 0x0F).to(tl.float32)
    k1_old = ((packed_old >> 4) & 0x0F).to(tl.float32)

    m0_old = _q4_code(k0_old) * scale
    m1_old = _q4_code(k1_old) * scale
    g0 = tl.load(G + idx0, mask0, 0.0).to(tl.float32)
    g1 = tl.load(G + idx1, mask1, 0.0).to(tl.float32)

    if IS_FIRST:
        m0_new = beta * m0_old + (1.0 - beta) * g0
        m1_new = beta * m1_old + (1.0 - beta) * g1
    else:
        m0_new = m0_old + (1.0 - beta) * g0
        m1_new = m1_old + (1.0 - beta) * g1

    a0 = tl.max(tl.where(mask0, tl.abs(m0_new), 0.0), axis=0)
    a1 = tl.max(tl.where(mask1, tl.abs(m1_new), 0.0), axis=0)
    new_scale = tl.maximum(tl.maximum(a0, a1), 1e-12)

    x0 = tl.minimum(tl.maximum(m0_new / new_scale, -1.0), 1.0)
    x1 = tl.minimum(tl.maximum(m1_new / new_scale, -1.0), 1.0)
    k0_new = _q4_quant_elem(x0, seed, idx0, USE_SR).to(tl.uint32) & 0x0F
    k1_new = _q4_quant_elem(x1, seed, idx1, USE_SR).to(tl.uint32) & 0x0F

    packed_new = (k0_new | (k1_new << 4)).to(tl.uint8)
    tl.store(M_Q4 + pair, packed_new, mask_pair)
    tl.store(M_S + pid, new_scale.to(tl.bfloat16))


@triton.jit
def _muon_momentum_q4(G, M_Q4, M_S, OUT, N, beta, seed, NESTEROV: tl.constexpr, USE_SR: tl.constexpr,
                      HALF_BLOCK: tl.constexpr):
    """Non-zero-G 4-bit Muon momentum update (quantizes once per step + writes Nesterov OUT)."""
    pid = tl.program_id(0)
    pair = pid * HALF_BLOCK + tl.arange(0, HALF_BLOCK)
    idx0 = pair * 2
    idx1 = idx0 + 1
    mask0 = idx0 < N
    mask1 = idx1 < N
    mask_pair = mask0

    scale = tl.load(M_S + pid).to(tl.float32)
    packed_old = tl.load(M_Q4 + pair, mask_pair, 0).to(tl.uint32)
    m0_old = _q4_code((packed_old & 0x0F).to(tl.float32)) * scale
    m1_old = _q4_code(((packed_old >> 4) & 0x0F).to(tl.float32)) * scale
    g0 = tl.load(G + idx0, mask0, 0.0).to(tl.float32)
    g1 = tl.load(G + idx1, mask1, 0.0).to(tl.float32)

    m0_new = beta * m0_old + (1.0 - beta) * g0
    m1_new = beta * m1_old + (1.0 - beta) * g1

    a0 = tl.max(tl.where(mask0, tl.abs(m0_new), 0.0), axis=0)
    a1 = tl.max(tl.where(mask1, tl.abs(m1_new), 0.0), axis=0)
    new_scale = tl.maximum(tl.maximum(a0, a1), 1e-12)

    x0 = tl.minimum(tl.maximum(m0_new / new_scale, -1.0), 1.0)
    x1 = tl.minimum(tl.maximum(m1_new / new_scale, -1.0), 1.0)
    k0_new = _q4_quant_elem(x0, seed, idx0, USE_SR).to(tl.uint32) & 0x0F
    k1_new = _q4_quant_elem(x1, seed, idx1, USE_SR).to(tl.uint32) & 0x0F

    tl.store(M_Q4 + pair, (k0_new | (k1_new << 4)).to(tl.uint8), mask_pair)
    tl.store(M_S + pid, new_scale.to(tl.bfloat16))

    u0 = beta * m0_new + (1.0 - beta) * g0 if NESTEROV else m0_new
    u1 = beta * m1_new + (1.0 - beta) * g1 if NESTEROV else m1_new
    tl.store(OUT + idx0, u0.to(tl.bfloat16), mask0)
    tl.store(OUT + idx1, u1.to(tl.bfloat16), mask1)


@triton.jit
def _muon_dequant_q4(M_Q4, M_S, OUT, N, HALF_BLOCK: tl.constexpr):
    """Dequantize packed 4-bit momentum to BF16 scratch buffer for Newton-Schulz."""
    pid = tl.program_id(0)
    pair = pid * HALF_BLOCK + tl.arange(0, HALF_BLOCK)
    idx0 = pair * 2
    idx1 = idx0 + 1
    mask0 = idx0 < N
    mask1 = idx1 < N
    scale = tl.load(M_S + pid).to(tl.float32)
    packed = tl.load(M_Q4 + pair, mask0, 0).to(tl.uint32)
    m0 = _q4_code((packed & 0x0F).to(tl.float32)) * scale
    m1 = _q4_code(((packed >> 4) & 0x0F).to(tl.float32)) * scale
    tl.store(OUT + idx0, m0.to(tl.bfloat16), mask0)
    tl.store(OUT + idx1, m1.to(tl.bfloat16), mask1)


@triton.jit
def _compensated_apply(P, U, E, N, lr, wd, scale, BLOCK: tl.constexpr):
    """Apply scaled update + decoupled decay to BF16 weights with error-feedback compensation."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    w = tl.load(P + idx, mask, 0.0).to(tl.float32)
    e = tl.load(E + idx, mask, 0.0).to(tl.float32)
    u = tl.load(U + idx, mask, 0.0).to(tl.float32)

    delta = e - lr * (scale * u + wd * (w + e))
    rounded = (w + delta).to(tl.bfloat16)
    tl.store(P + idx, rounded, mask)
    tl.store(E + idx, delta - (rounded.to(tl.float32) - w), mask)


@triton.jit
def _sr_apply(P, U, N, lr, wd, scale, seed, BLOCK: tl.constexpr):
    """Apply scaled update + decoupled decay to BF16 weights with unbiased stochastic rounding (no E buffer)."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    w = tl.load(P + idx, mask, 0.0).to(tl.float32)
    u = tl.load(U + idx, mask, 0.0).to(tl.float32)

    w_new = w - lr * (scale * u + wd * w)
    tl.store(P + idx, _f32_to_bf16_sr(w_new, seed, idx), mask)


@triton.jit
def _compact_adam_sr_update(P, G, M, V, N, lr, decay, inv_m, inv_v, seed,
                            LOOKAHEAD: tl.constexpr, BLOCK: tl.constexpr):
    """Compact-NAG update with BF16 moments and unbiased stochastic rounding (no E buffer)."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    w = tl.load(P + idx, mask, 0.0).to(tl.float32)
    g = tl.load(G + idx, mask, 0.0).to(tl.float32)
    m = 0.9 * tl.load(M + idx, mask, 0.0).to(tl.float32) + 0.1 * g
    v = 0.95 * tl.load(V + idx, mask, 0.0).to(tl.float32) + 0.05 * g * g
    tl.store(M + idx, m.to(tl.bfloat16), mask)
    tl.store(V + idx, v.to(tl.bfloat16), mask)
    if LOOKAHEAD:
        m = 0.9 * m + 0.1 * g
    direction = m * inv_m / (tl.sqrt(v * inv_v) + 1e-8)
    w_new = w - lr * (direction + decay * w)
    tl.store(P + idx, _f32_to_bf16_sr(w_new, seed, idx), mask)


@torch.compile
def newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compiled quintic Newton-Schulz orthogonalization in BF16. Supports 2D [m, n] or batched [c, m, n]."""
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = G.size(-2) > G.size(-1)
    X = G.mT if transposed else G
    norm = X.float().norm(dim=(-2, -1), keepdim=True).to(X.dtype) + 1e-7
    X = X / norm
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.mT if transposed else X).contiguous()


class CompactMuon(torch.optim.Optimizer):
    """Hybrid optimizer:
    - 'muon' groups: blockwise 8-bit or packed 4-bit momentum + compiled batched NS5 + BF16 weights (EF or SR).
      Optional zero_grad_accum=True folds each microbatch gradient directly into quantized momentum via
      post-accumulate backward hooks and frees p.grad immediately (eliminating the 2 B/p gradient buffer!).
    - 'adam' groups: Compact-NAG (BF16 m, v, with EF or SR).
    """

    def __init__(self, groups, lr: float, muon_lr: float, momentum: float = 0.95,
                 ns_steps: int = 5, nesterov: bool = True, adam_lookahead: bool = True,
                 block_size: int = None, max_batch_elems: int = 32_000_000,
                 stochastic_rounding: bool = False, sr_seed: int = 12345,
                 momentum_bits: int = 8, zero_grad_accum: bool = False,
                 momentum_sr: bool = True):
        if momentum_bits not in (4, 8):
            raise ValueError("momentum_bits must be 4 or 8")
        if block_size is None:
            block_size = 64 if momentum_bits == 4 else (128 if zero_grad_accum else 256)
        if momentum_bits == 4 and (block_size % 2 != 0):
            raise ValueError("block_size must be even for 4-bit momentum")
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            weight_decay=0.0,
            kind="adam",
            chunks=1,
            momentum=momentum,
            ns_steps=ns_steps,
            nesterov=nesterov,
            lookahead=adam_lookahead,
            block_size=block_size,
        )
        super().__init__(groups, defaults)
        self.max_batch_elems = max_batch_elems
        self.stochastic_rounding = stochastic_rounding
        self.momentum_bits = momentum_bits
        self.zero_grad_accum = zero_grad_accum
        self.momentum_sr = momentum_sr
        self._sr_counter = int(sr_seed)
        self._step_id = 1
        self._hooks = []
        if self.zero_grad_accum:
            self._register_zero_g_hooks()

    def _next_seed(self) -> int:
        self._sr_counter = (self._sr_counter + 0x9E3779B9) & 0x7FFFFFFF
        return self._sr_counter

    def _init_muon_state(self, p: torch.Tensor, bs: int):
        state = self.state[p]
        if state:
            return state
        n = p.numel()
        n_blocks = triton.cdiv(n, bs)
        dev = p.device
        if self.momentum_bits == 8:
            state["m_q"] = torch.zeros(n, device=dev, dtype=torch.int8)
        else:
            state["m_q"] = torch.zeros(triton.cdiv(n, 2), device=dev, dtype=torch.uint8)
        state["m_s"] = torch.zeros(n_blocks, device=dev, dtype=torch.bfloat16)
        state["last_step"] = 0
        if not self.stochastic_rounding:
            state["error"] = torch.zeros_like(p)
        return state

    def _register_zero_g_hooks(self):
        for group in self.param_groups:
            if group["kind"] != "muon":
                continue
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                def _make_hook(grp):
                    def _hook(param):
                        g = param.grad
                        if g is None:
                            return
                        if not (param.is_cuda and param.dtype == torch.bfloat16 and param.is_contiguous()):
                            raise ValueError("zero_grad_accum expects contiguous CUDA BF16 Muon params")
                        if not g.is_contiguous():
                            g = g.contiguous()
                        bs = int(grp["block_size"])
                        beta = float(grp["momentum"])
                        state = self._init_muon_state(param, bs)
                        is_first = (state["last_step"] != self._step_id)
                        state["last_step"] = self._step_id
                        n = param.numel()
                        n_blocks = triton.cdiv(n, bs)
                        with torch.cuda.device(param.device):
                            if self.momentum_bits == 8:
                                _muon_accum_q8[(n_blocks,)](
                                    g, state["m_q"], state["m_s"], n, beta,
                                    self._next_seed(), is_first, self.momentum_sr, bs,
                                )
                            else:
                                _muon_accum_q4[(n_blocks,)](
                                    g, state["m_q"], state["m_s"], n, beta,
                                    self._next_seed(), is_first, self.momentum_sr, bs // 2,
                                )
                        # Free gradient buffer immediately so peak grad VRAM is 1 layer, not whole model!
                        param.grad = None
                    return _hook
                self._hooks.append(p.register_post_accumulate_grad_hook(_make_hook(group)))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def zero_grad(self, set_to_none: bool = True):
        super().zero_grad(set_to_none=set_to_none)
        self._step_id += 1

    def state_bytes_breakdown(self):
        """Return exact persistent bytes for (params, grads, muon_opt, adam_opt) across managed params."""
        p_b = g_b = m_b = a_b = 0
        muon_params = adam_params = 0
        for group in self.param_groups:
            is_muon = (group["kind"] == "muon")
            for p in group["params"]:
                pb = p.numel() * p.element_size()
                gb = (p.grad.numel() * p.grad.element_size()) if p.grad is not None else 0
                p_b += pb
                g_b += gb
                if is_muon:
                    muon_params += p.numel()
                else:
                    adam_params += p.numel()
                st = self.state.get(p, {})
                sb = sum(v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor))
                if is_muon:
                    m_b += sb
                else:
                    a_b += sb
        return dict(
            param_bytes=p_b, grad_bytes=g_b, muon_opt_bytes=m_b, adam_opt_bytes=a_b,
            muon_params=muon_params, adam_params=adam_params,
            muon_bytes_per_param=(muon_params * 2 + m_b) / max(muon_params, 1) if self.zero_grad_accum
            else (muon_params * 4 + m_b) / max(muon_params, 1),
        )

    @torch.no_grad()
    def step(self):
        scratch = None
        use_sr = self.stochastic_rounding
        for group in self.param_groups:
            kind = group["kind"]
            wd = float(group["weight_decay"])
            if kind == "muon":
                lr = float(group["muon_lr"])
                beta = float(group["momentum"])
                ns_steps = int(group["ns_steps"])
                nesterov = bool(group["nesterov"])
                chunks = int(group["chunks"])
                bs = int(group["block_size"])

                buckets = {}
                for p in group["params"]:
                    if self.zero_grad_accum:
                        st = self.state.get(p)
                        if not st or st.get("last_step", 0) != self._step_id:
                            continue
                    else:
                        if p.grad is None:
                            continue
                        if not p.grad.is_contiguous():
                            p.grad = p.grad.contiguous()
                    if not (p.is_cuda and p.dtype == torch.bfloat16 and p.is_contiguous() and p.ndim in (2, 3)):
                        raise ValueError("CompactMuon muon group expects contiguous CUDA BF16 2D/3D tensors")
                    rows, cols = p.numel() // p.shape[-1], p.shape[-1]
                    buckets.setdefault((rows, cols), []).append(p)

                for (rows, cols), plist in buckets.items():
                    assert rows % chunks == 0, f"rows {rows} not divisible by chunks {chunks}"
                    m, k = rows // chunks, cols
                    n = rows * cols
                    n_blocks = triton.cdiv(n, bs)
                    rms_scale = 0.2 * math.sqrt(max(m, k))
                    chunk_elems = m * k

                    # Sub-chunk huge single tensors (e.g. 10B MoE 3D expert tensors) to bound NS5 scratch!
                    if self.zero_grad_accum and n > self.max_batch_elems and chunks > 1 and (chunk_elems % bs == 0):
                        chunks_per_slice = max(1, self.max_batch_elems // chunk_elems)
                        slice_elems_max = chunks_per_slice * chunk_elems
                        dev = plist[0].device
                        if scratch is None or scratch.numel() < slice_elems_max:
                            scratch = torch.empty(slice_elems_max, device=dev, dtype=torch.bfloat16)
                        for p in plist:
                            state = self.state[p]
                            p_flat = p.view(-1)
                            for c0 in range(0, chunks, chunks_per_slice):
                                c1 = min(chunks, c0 + chunks_per_slice)
                                nc = c1 - c0
                                s_elem = c0 * chunk_elems
                                sn = nc * chunk_elems
                                sb0 = s_elem // bs
                                sn_blocks = triton.cdiv(sn, bs)
                                u_buf = scratch[:sn]
                                with torch.cuda.device(dev):
                                    if self.momentum_bits == 8:
                                        _muon_dequant_q8[(sn_blocks,)](
                                            state["m_q"][s_elem : s_elem + sn],
                                            state["m_s"][sb0 : sb0 + sn_blocks],
                                            u_buf, sn, bs,
                                        )
                                    else:
                                        _muon_dequant_q4[(sn_blocks,)](
                                            state["m_q"][s_elem // 2 : (s_elem + sn) // 2],
                                            state["m_s"][sb0 : sb0 + sn_blocks],
                                            u_buf, sn, bs // 2,
                                        )
                                u_orth = newton_schulz5(u_buf.view(nc, m, k), steps=ns_steps).view(sn)
                                with torch.cuda.device(dev):
                                    grid = (triton.cdiv(sn, 1024),)
                                    if use_sr:
                                        _sr_apply[grid](
                                            p_flat[s_elem : s_elem + sn], u_orth, sn, lr, wd,
                                            rms_scale, self._next_seed(), 1024,
                                        )
                                    else:
                                        _compensated_apply[grid](
                                            p_flat[s_elem : s_elem + sn], u_orth,
                                            state["error"].view(-1)[s_elem : s_elem + sn],
                                            sn, lr, wd, rms_scale, 1024,
                                        )
                        continue

                    per_batch = max(1, self.max_batch_elems // n)
                    for start in range(0, len(plist), per_batch):
                        batch = plist[start : start + per_batch]
                        total_n = len(batch) * n
                        dev = batch[0].device
                        if scratch is None or scratch.numel() < total_n:
                            scratch = torch.empty(total_n, device=dev, dtype=torch.bfloat16)
                        u_buf = scratch[:total_n].view(len(batch), n)

                        with torch.cuda.device(dev):
                            for bi, p in enumerate(batch):
                                state = self._init_muon_state(p, bs)
                                if self.zero_grad_accum:
                                    if self.momentum_bits == 8:
                                        _muon_dequant_q8[(n_blocks,)](
                                            state["m_q"], state["m_s"], u_buf[bi], n, bs,
                                        )
                                    else:
                                        _muon_dequant_q4[(n_blocks,)](
                                            state["m_q"], state["m_s"], u_buf[bi], n, bs // 2,
                                        )
                                else:
                                    if self.momentum_bits == 8:
                                        _muon_momentum_q8[(n_blocks,)](
                                            p.grad, state["m_q"], state["m_s"], u_buf[bi],
                                            n, beta, nesterov, bs,
                                        )
                                    else:
                                        _muon_momentum_q4[(n_blocks,)](
                                            p.grad, state["m_q"], state["m_s"], u_buf[bi],
                                            n, beta, self._next_seed(), nesterov, self.momentum_sr, bs // 2,
                                        )

                        u_orth = newton_schulz5(
                            u_buf.view(len(batch) * chunks, m, k), steps=ns_steps
                        ).view(len(batch), n)

                        with torch.cuda.device(dev):
                            grid = (triton.cdiv(n, 1024),)
                            for bi, p in enumerate(batch):
                                if use_sr:
                                    _sr_apply[grid](
                                        p, u_orth[bi], n, lr, wd, rms_scale, self._next_seed(), 1024,
                                    )
                                else:
                                    _compensated_apply[grid](
                                        p, u_orth[bi], self.state[p]["error"], n, lr, wd, rms_scale, 1024,
                                    )
            else:
                lr = float(group["lr"])
                ahead = bool(group["lookahead"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if not (p.is_cuda and p.dtype == torch.bfloat16 and p.is_contiguous()
                            and p.grad.is_contiguous()):
                        raise ValueError("CompactMuon adam group expects contiguous CUDA BF16 tensors")
                    state = self.state[p]
                    if not state:
                        state.update(
                            step=0,
                            m=torch.zeros_like(p),
                            v=torch.zeros_like(p),
                        )
                        if not use_sr:
                            state["error"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    inv_m = 1.0 / (1.0 - 0.9 ** (t + int(ahead)))
                    inv_v = 1.0 / (1.0 - 0.95 ** t)
                    with torch.cuda.device(p.device):
                        grid = (triton.cdiv(p.numel(), 1024),)
                        if use_sr:
                            _compact_adam_sr_update[grid](
                                p, p.grad, state["m"], state["v"], p.numel(),
                                lr, wd, inv_m, inv_v, self._next_seed(), ahead, 1024,
                            )
                        else:
                            _compact_adam_update[grid](
                                p, p.grad, state["m"], state["v"], state["error"], p.numel(),
                                lr, wd, inv_m, inv_v, ahead, False, 1024,
                            )


@torch.compile
def _ce_chunk_fwd_only(xc: torch.Tensor, weight: torch.Tensor, bias, yc: torch.Tensor):
    logits = F.linear(xc, weight, bias).float()
    return F.cross_entropy(logits, yc, reduction="sum")


@torch.compile
def _ce_chunk_fwd_bwd(xc: torch.Tensor, weight: torch.Tensor, bias, yc: torch.Tensor, inv_n: float):
    """Single-pass chunked lm_head + cross-entropy + gradients (eliminates redundant forward GEMM)."""
    logits = F.linear(xc, weight, bias).float()
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    target_logits = logits.gather(1, yc.unsqueeze(1))
    loss_sum = (lse - target_logits).sum()
    probs = (logits - lse).exp()
    probs.scatter_add_(1, yc.unsqueeze(1), torch.full((yc.shape[0], 1), -1.0, device=yc.device, dtype=torch.float32))
    probs = probs * inv_n
    db_c = probs.sum(dim=0) if bias is not None else None
    dlogits = probs.to(xc.dtype)
    dx_c = dlogits @ weight
    dw_c = dlogits.T @ xc
    return loss_sum, dx_c, dw_c, db_c


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, targets, chunk_size: int):
        n = x.shape[0]
        inv_n = 1.0 / n
        total_loss = torch.zeros((), device=x.device, dtype=torch.float32)

        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or (bias is not None and ctx.needs_input_grad[2])
        if not need_grad:
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                total_loss += _ce_chunk_fwd_only(x[s:e], weight, bias, targets[s:e])
            return total_loss * inv_n

        dx = torch.empty_like(x)
        dw = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        db = torch.zeros(bias.shape, device=bias.device, dtype=torch.float32) if bias is not None else None

        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            loss_c, dx_c, dw_c, db_c = _ce_chunk_fwd_bwd(x[s:e], weight, bias, targets[s:e], inv_n)
            total_loss += loss_c
            dx[s:e] = dx_c
            dw.add_(dw_c.float())
            if db is not None:
                db.add_(db_c)

        ctx.save_for_backward(dx, dw.to(weight.dtype), db.to(bias.dtype) if db is not None else None)
        return total_loss * inv_n

    @staticmethod
    def backward(ctx, grad_output):
        dx, dw, db = ctx.saved_tensors
        g = grad_output.to(dx.dtype)
        return dx * g, dw * g, (db * g if db is not None else None), None, None


def chunked_linear_ce(x: torch.Tensor, weight: torch.Tensor, bias, targets: torch.Tensor,
                      chunk_size: int = 2048) -> torch.Tensor:
    return _ChunkedLinearCE.apply(
        x.reshape(-1, x.shape[-1]).contiguous(), weight, bias, targets.reshape(-1).contiguous(), chunk_size
    )
