"""Export a Yunagi checkpoint (.bin TSKI v1 or .tsk2 TSK2 v2) to a standard HuggingFace model folder.

Generates a ready-to-upload HuggingFace repository containing:
  - model.safetensors        (BF16 lossless, or FP8 E4M3 + F32 weight_scale_inv)
  - config.json              (with auto_map & optional quantization_config)
  - configuration_yunagi.py  (PretrainedConfig)
  - modeling_yunagi.py       (PreTrainedModel + GenerationMixin with KV-cache & Engram)
  - tokenizer.json / tokenizer_config.json / special_tokens_map.json
  - README.md                (HuggingFace model card)

Usage:
  # Lossless BF16 export (ideal for HF upload & downstream GGUF / AWQ / EXL2 conversion)
  python scripts/export_hf.py \
    --ckpt checkpoints/yunagi_286m_engram150m_1200m_smolchat.bin \
    --config configs/dense-135m-engram150m.conf \
    --out exports/yunagi-286m-smolchat-bf16 \
    --dtype bf16

  # Compact FP8 (F8_E4M3 + F32 weight_scale_inv) export (~2x smaller on disk & VRAM)
  python scripts/export_hf.py \
    --ckpt checkpoints/yunagi_286m_engram150m_1200m_smolchat.bin \
    --config configs/dense-135m-engram150m.conf \
    --out exports/yunagi-286m-smolchat-fp8 \
    --dtype fp8
"""
import argparse
import json
import os
import shutil
import struct
import numpy as np
import torch
from safetensors.torch import save_file


# ============================================================================
# 1. Parse Yunagi .conf File
# ============================================================================
def parse_param_count(s: str) -> int:
    s = s.strip().lower()
    if s.endswith("b"):
        return round(float(s[:-1]) * 1_000_000_000)
    if s.endswith("m"):
        return round(float(s[:-1]) * 1_000_000)
    if s.endswith("k"):
        return round(float(s[:-1]) * 1_000)
    return int(round(float(s)))


def parse_bool(s: str) -> bool:
    return s.strip().lower() in ("1", "true", "yes", "on")


def load_yunagi_conf(path: str) -> dict:
    cfg = {
        "name": os.path.splitext(os.path.basename(path))[0],
        "vocab": 32768,
        "d": 768,
        "layers": 12,
        "heads": 12,
        "hd": 64,
        "d_ff": 2048,
        "n_experts": 0,
        "top_k": 0,
        "d_exp": 0,
        "d_shared": 0,
        "seq_len": 512,
        "tied_embed": False,
        "qk_norm": True,
        "v_resid": True,
        "sota": False,
        "sota_arch": False,
        "use_ogate": False,
        "use_unet": False,
        "relu2": False,
        "softcap": 0.0,
        "use_lm_bias": True,
        "seed": 12345,
        "engram": False,
        "engram_params": 256_000_000,
        "engram_layers": [2],
        "engram_heads": 4,
        "engram_dhead": 64,
    }
    has_d_ff = False
    ov_relu2 = None
    ov_ogate = None
    ov_unet = None
    ov_softcap = None
    ov_lm_bias = None

    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("["):
                continue
            k, v = line.split("=", 1) if "=" in line else line.split(":", 1)
            k = k.strip().lower().replace("-", "_")
            v = v.strip().strip('"').strip("'")
            if k == "name":
                cfg["name"] = v
            elif k in ("vocab", "vocab_size"):
                cfg["vocab"] = int(v)
            elif k in ("d", "d_model", "hidden"):
                cfg["d"] = int(v)
            elif k in ("l", "layers", "n_layers"):
                cfg["layers"] = int(v)
            elif k in ("h", "heads", "n_heads"):
                cfg["heads"] = int(v)
            elif k in ("hd", "head_dim"):
                cfg["hd"] = int(v)
            elif k == "d_ff":
                cfg["d_ff"] = int(v)
                has_d_ff = True
            elif k == "n_experts":
                cfg["n_experts"] = int(v)
            elif k == "top_k":
                cfg["top_k"] = int(v)
            elif k == "d_exp":
                cfg["d_exp"] = int(v)
            elif k == "d_shared":
                cfg["d_shared"] = int(v)
            elif k in ("seq_len", "context", "ctx"):
                cfg["seq_len"] = int(v)
            elif k == "tied_embed":
                cfg["tied_embed"] = parse_bool(v)
            elif k == "qk_norm":
                cfg["qk_norm"] = parse_bool(v)
            elif k == "v_resid":
                cfg["v_resid"] = parse_bool(v)
            elif k == "sota":
                cfg["sota"] = parse_bool(v)
            elif k == "sota_arch":
                cfg["sota_arch"] = parse_bool(v)
            elif k == "use_ogate":
                ov_ogate = parse_bool(v)
            elif k == "use_unet":
                ov_unet = parse_bool(v)
            elif k == "relu2":
                ov_relu2 = parse_bool(v)
            elif k == "softcap":
                ov_softcap = float(v)
            elif k == "use_lm_bias":
                ov_lm_bias = parse_bool(v)
            elif k == "seed":
                cfg["seed"] = int(v)
            elif k == "engram":
                cfg["engram"] = parse_bool(v)
            elif k == "engram_params":
                cfg["engram"] = True
                cfg["engram_params"] = parse_param_count(v)
            elif k == "engram_layers":
                cfg["engram"] = True
                cfg["engram_layers"] = [int(x.strip()) for x in v.split(",") if x.strip()]
            elif k == "engram_heads":
                cfg["engram"] = True
                cfg["engram_heads"] = int(v)
            elif k == "engram_dhead":
                cfg["engram"] = True
                cfg["engram_dhead"] = int(v)

    if cfg["sota"]:
        cfg["sota_arch"] = True
        cfg["use_ogate"] = True
        cfg["use_unet"] = True
        cfg["softcap"] = 15.0
        cfg["use_lm_bias"] = False
        if cfg["n_experts"] == 0:
            cfg["relu2"] = True
            if not has_d_ff:
                cfg["d_ff"] = 4 * cfg["d"]
    if ov_relu2 is not None:
        cfg["relu2"] = ov_relu2
    if ov_ogate is not None:
        cfg["use_ogate"] = ov_ogate
    if ov_unet is not None:
        cfg["use_unet"] = ov_unet
    if ov_softcap is not None:
        cfg["softcap"] = ov_softcap
    if ov_lm_bias is not None:
        cfg["use_lm_bias"] = ov_lm_bias
    return cfg


# ============================================================================
# 2. Load TSKI v1 (.bin) or TSK2 v2 (.tsk2) Checkpoint Weights
# ============================================================================
def load_yunagi_weights(path: str) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    raw_entries: dict[str, bytes] = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic == b"TSKI":
            ver, n_tensors = struct.unpack("<II", f.read(8))
            assert ver == 1, f"Unsupported TSKI version: {ver}"
            for _ in range(n_tensors):
                (nlen,) = struct.unpack("<I", f.read(4))
                name = f.read(nlen).decode("utf-8")
                (nel,) = struct.unpack("<Q", f.read(8))
                raw = np.frombuffer(f.read(nel * 2), dtype=np.uint16).copy()
                tensors[name] = torch.from_numpy(raw).view(torch.bfloat16)
        elif magic == b"TSK2":
            ver, _step, _adam_step, _sr_seed, n_entries = struct.unpack("<IQQII", f.read(28))
            assert ver == 2, f"Unsupported TSK2 version: {ver}"
            for _ in range(n_entries):
                (nlen,) = struct.unpack("<I", f.read(4))
                name = f.read(nlen).decode("utf-8")
                (nbytes,) = struct.unpack("<Q", f.read(8))
                # Extract weights (.w, .eng_w), FP8 expert scales (.sc), and MoE expert_bias; skip optimizer states
                if name.endswith(".w") or name.endswith(".eng_w") or name.endswith(".sc") or name.endswith(".expert_bias"):
                    raw_entries[name] = f.read(nbytes)
                else:
                    f.seek(nbytes, os.SEEK_CUR)
            for name, buf in raw_entries.items():
                if name.endswith(".sc"):
                    arr = np.frombuffer(buf, dtype=np.float32).copy()
                    tensors[name] = torch.from_numpy(arr)
                elif name.endswith(".expert_bias"):
                    arr = np.frombuffer(buf, dtype=np.float32).copy()
                    tensors[name] = torch.from_numpy(arr)
                elif name.endswith(".eng_w"):
                    arr = np.frombuffer(buf, dtype=np.uint16).copy()
                    tensors[name[:-6] + ".eng_table"] = torch.from_numpy(arr).view(torch.bfloat16)
                elif name.endswith(".w"):
                    base = name[:-2]
                    if (base + ".sc") in raw_entries:
                        # Native FP8 E4M3FN MoE expert weight!
                        arr = np.frombuffer(buf, dtype=np.uint8).copy()
                        tensors[base] = torch.from_numpy(arr).view(torch.float8_e4m3fn)
                    else:
                        arr = np.frombuffer(buf, dtype=np.uint16).copy()
                        tensors[base] = torch.from_numpy(arr).view(torch.bfloat16)
        else:
            raise ValueError(f"Unrecognized Yunagi checkpoint magic: {magic!r} (expected TSKI or TSK2)")
    return tensors


def quantize_fp8_e4m3_per_expert(w_3d_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [E, R, C] BF16 experts -> (float8_e4m3fn [E, R, C], float32 [E] scale_inv)."""
    e_cnt = w_3d_bf16.shape[0]
    w_f32 = w_3d_bf16.float()
    amax = w_f32.abs().amax(dim=(1, 2))
    scale_inv = (amax / FP8_MAX).clamp(min=1e-12)
    q = (w_f32 / scale_inv.view(e_cnt, 1, 1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), scale_inv.to(torch.float32).contiguous()


# ============================================================================
# 3. FP8 E4M3 Quantization Helper (Standard Per-Tensor Scale)
# ============================================================================
FP8_MAX = 448.0


def quantize_fp8_e4m3(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 weight -> (float8_e4m3fn, float32 weight_scale_inv) so w ≈ w_fp8.float() * scale_inv."""
    w_f32 = w_bf16.float()
    amax = float(w_f32.abs().max().item())
    scale_inv = max(amax / FP8_MAX, 1e-12)
    q = (w_f32 / scale_inv).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.contiguous(), torch.tensor(scale_inv, dtype=torch.float32)


# ============================================================================
# 4. Self-Contained HuggingFace Custom Code Templates
# ============================================================================
CONFIGURATION_PY = '''"""HuggingFace PretrainedConfig for Yunagi (SOTA v4 + Optional Qwen4/DeepSeek Engram)."""
from transformers import PretrainedConfig


class YunagiConfig(PretrainedConfig):
    model_type = "yunagi"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        head_dim: int = 64,
        intermediate_size: int = 3072,
        num_experts: int = 0,
        num_experts_per_tok: int = 0,
        moe_intermediate_size: int = 0,
        shared_intermediate_size: int = 0,
        max_position_embeddings: int = 2048,
        tie_word_embeddings: bool = False,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 100000.0,
        qk_norm: bool = True,
        v_resid: bool = True,
        sota_arch: bool = True,
        use_ogate: bool = True,
        use_unet: bool = True,
        relu2: bool = True,
        attn_scale_mult: float = 1.44,
        logit_softcap: float = 15.0,
        use_lm_bias: bool = False,
        engram: bool = False,
        engram_layers=None,
        engram_params: int = 150_000_000,
        engram_heads: int = 4,
        engram_dhead: int = 64,
        engram_primes=None,
        engram_seed: int = 12345,
        engram_conv_kernel: int = 4,
        engram_conv_dilation: int = 3,
        fp8_weights: bool = False,
        eos_token_id: int = 0,
        pad_token_id: int = 1,
        bos_token_id: int = 0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.qk_norm = qk_norm
        self.v_resid = v_resid
        self.sota_arch = sota_arch
        self.use_ogate = use_ogate
        self.use_unet = use_unet
        self.relu2 = relu2
        self.attn_scale_mult = attn_scale_mult
        self.logit_softcap = logit_softcap
        self.use_lm_bias = use_lm_bias
        self.engram = engram
        self.engram_layers = list(engram_layers) if engram_layers is not None else []
        self.engram_params = engram_params
        self.engram_heads = engram_heads
        self.engram_dhead = engram_dhead
        self.engram_primes = list(engram_primes) if engram_primes is not None else None
        self.engram_seed = engram_seed
        self.engram_conv_kernel = engram_conv_kernel
        self.engram_conv_dilation = engram_conv_dilation
        self.fp8_weights = fp8_weights
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            **kwargs,
        )
'''


MODELING_PY = '''"""HuggingFace PreTrainedModel for Yunagi (SOTA v4 + Qwen4/DeepSeek Engram, BF16 & FP8)."""
import math
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_yunagi import YunagiConfig

MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _next_distinct_prime(n: int, used: set) -> int:
    n = max(n, 101)
    if n % 2 == 0:
        n += 1
    while True:
        if _is_prime(n) and n not in used:
            return n
        n += 2


def _build_engram_heads(layer_idx: int, target_params: int, heads_per_order: int, d_head: int, seed: int, primes_override=None):
    total_heads = 2 * heads_per_order
    target_rows = max(target_params // d_head, total_heads * 1024)
    bi_rows_each = max((target_rows * 2) // (5 * heads_per_order), 1024)
    tri_rows_each = max((target_rows * 3) // (5 * heads_per_order), 1024)
    used = set()
    heads = []
    row_offset = 0
    hseed = _splitmix64(seed ^ (((layer_idx + 1) * 0x517CC1B727220A95) & MASK64))
    hi_idx = 0
    for order_idx in range(2):
        order = order_idx + 2
        want = bi_rows_each if order == 2 else tri_rows_each
        for _ in range(heads_per_order):
            if primes_override is not None and len(primes_override) == total_heads:
                p = int(primes_override[hi_idx])
            else:
                p = _next_distinct_prime(want, used)
            hi_idx += 1
            used.add(p)
            hseed = _splitmix64(hseed)
            m0 = _splitmix64(hseed) | 1
            m1 = _splitmix64(m0) | 1
            m2 = _splitmix64(m1) | 1
            xor_seed = _splitmix64(m2)
            heads.append((order, p, row_offset, m0, m1, m2, xor_seed))
            row_offset += p
    return heads, row_offset


def _rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    f = x.float()
    return (f * torch.rsqrt(f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class YunagiLinear(nn.Module):
    """Linear layer supporting both standard BF16/FP32 weights and FP8 (F8_E4M3 + weight_scale_inv)."""

    def __init__(self, in_features: int, out_features: int, fp8: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fp8 = fp8
        if fp8:
            self.register_buffer("weight", torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn))
            self.register_buffer("weight_scale_inv", torch.ones((), dtype=torch.float32))
        else:
            self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp8:
            w = (self.weight.float() * self.weight_scale_inv).to(x.dtype)
        else:
            w = self.weight.to(x.dtype)
        return F.linear(x, w)


class YunagiEngram(nn.Module):
    """Qwen4 / DeepSeek-style O(1) hashed bigram + trigram conditional memory with dilated causal conv."""

    def __init__(self, config: YunagiConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.d = config.hidden_size
        self.d_head = config.engram_dhead
        self.total_heads = 2 * config.engram_heads
        self.d_mem = self.total_heads * self.d_head
        self.ksz = config.engram_conv_kernel
        self.dil = config.engram_conv_dilation
        self.eps = config.rms_norm_eps
        self.fp8 = config.fp8_weights

        self.heads, self.total_rows = _build_engram_heads(
            layer_idx, config.engram_params, config.engram_heads, config.engram_dhead, config.engram_seed,
            primes_override=config.engram_primes,
        )
        if self.fp8:
            self.register_buffer("table", torch.zeros((self.total_rows, self.d_head), dtype=torch.float8_e4m3fn))
            self.register_buffer("table_scale_inv", torch.ones((), dtype=torch.float32))
        else:
            self.table = nn.Parameter(torch.empty((self.total_rows, self.d_head), dtype=torch.bfloat16))
        self.wk = YunagiLinear(self.d_mem, self.d, fp8=self.fp8)
        self.wv = YunagiLinear(self.d_mem, self.d, fp8=self.fp8)
        self.w_conv = nn.Parameter(torch.zeros((self.ksz, self.d), dtype=torch.bfloat16))

    def _hash_batch(self, input_ids: torch.Tensor, prev_t1: Optional[torch.Tensor], prev_t2: Optional[torch.Tensor]) -> torch.Tensor:
        # input_ids: [B, T] on CPU/GPU -> returns row_ids [B, T, H_tot] int64 on table.device
        ids_cpu = input_ids.detach().to("cpu").tolist()
        bsz, seqlen = len(ids_cpu), len(ids_cpu[0])
        p1 = prev_t1.detach().to("cpu").tolist() if prev_t1 is not None else [0] * bsz
        p2 = prev_t2.detach().to("cpu").tolist() if prev_t2 is not None else [0] * bsz
        out = torch.empty((bsz, seqlen, self.total_heads), dtype=torch.long)
        for b in range(bsz):
            seq = ids_cpu[b]
            t1_cur, t2_cur = int(p1[b]), int(p2[b])
            for t in range(seqlen):
                t0 = int(seq[t])
                x0 = (t0 + 1) & MASK64
                x1 = (t1_cur + 1) & MASK64
                x2 = (t2_cur + 1) & MASK64
                for hi, (order, prime, row_off, m0, m1, m2, xor_seed) in enumerate(self.heads):
                    mix = ((x0 * m0) & MASK64) ^ ((x1 * m1) & MASK64) ^ xor_seed
                    if order >= 3:
                        mix ^= (x2 * m2) & MASK64
                    mix ^= mix >> 33
                    mix = (mix * 0xFF51AFD7ED558CCD) & MASK64
                    mix ^= mix >> 33
                    out[b, t, hi] = row_off + (mix % prime)
                t2_cur = t1_cur
                t1_cur = t0
        return out.to(self.table.device)

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        prev_t1: Optional[torch.Tensor],
        prev_t2: Optional[torch.Tensor],
        vnorm_hist: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = h.shape
        rids = self._hash_batch(input_ids, prev_t1, prev_t2)
        if self.fp8:
            # Index via uint8 view so Float8_e4m3fn lookup works on both CPU and CUDA!
            e_raw = self.table.view(torch.uint8)[rids].view(torch.float8_e4m3fn)
            e_mem = (e_raw.float() * self.table_scale_inv).to(h.dtype)
        else:
            e_mem = self.table[rids].to(h.dtype)
        e_mem = e_mem.to(h.device).view(bsz, seqlen, self.d_mem)

        k_e = self.wk(e_mem)
        v_e = self.wv(e_mem)
        dot = (_rmsnorm(h, self.eps).float() * _rmsnorm(k_e, self.eps).float()).sum(dim=-1, keepdim=True)
        alpha = torch.sigmoid(dot / math.sqrt(self.d)).to(h.dtype)
        v_tilde = alpha * v_e
        v_norm = _rmsnorm(v_tilde, self.eps)

        # Causal dilated depthwise conv1d (ksz=4, dil=3) using sliding history
        max_hist = (self.ksz - 1) * self.dil
        if vnorm_hist is not None and vnorm_hist.shape[1] > 0:
            full_v = torch.cat([vnorm_hist, v_norm], dim=1)
            hist_len = vnorm_hist.shape[1]
        else:
            full_v = v_norm
            hist_len = 0

        w_c = self.w_conv.to(h.dtype)
        c = v_norm * w_c[0]
        for m in range(1, self.ksz):
            off = m * self.dil
            start = hist_len - off
            if start >= 0:
                c = c + full_v[:, start : start + seqlen, :] * w_c[m]
            else:
                valid = seqlen + start
                if valid > 0:
                    c[:, -valid:, :] = c[:, -valid:, :] + full_v[:, :valid, :] * w_c[m]

        new_hist = full_v[:, -max_hist:, :].detach()
        return h + v_tilde + F.silu(c), new_hist


class YunagiMoE(nn.Module):
    """DeepSeek-V3 / Yunagi MoE: sigmoid + expert_bias top-k routing, shared SwiGLU expert, routed SwiGLU or ReLU^2 experts."""
    def __init__(self, config: YunagiConfig):
        super().__init__()
        self.config = config
        d = config.hidden_size
        e = config.num_experts
        d_exp = config.moe_intermediate_size
        d_sh = config.shared_intermediate_size
        self.top_k = config.num_experts_per_tok
        self.relu2 = config.relu2
        self.fp8 = config.fp8_weights

        self.router = nn.Linear(d, e, bias=False, dtype=torch.bfloat16)
        self.expert_bias = nn.Parameter(torch.zeros(e, dtype=torch.float32), requires_grad=False)
        self.sh_w13 = YunagiLinear(d, 2 * d_sh, fp8=config.fp8_weights)
        self.sh_w2 = YunagiLinear(d_sh, d, fp8=config.fp8_weights)

        up_rows = d_exp if config.relu2 else 2 * d_exp
        w_dtype = torch.float8_e4m3fn if config.fp8_weights else torch.bfloat16
        self.exp_up = nn.Parameter(torch.empty((e, up_rows, d), dtype=w_dtype), requires_grad=False)
        self.exp_down = nn.Parameter(torch.empty((e, d, d_exp), dtype=w_dtype), requires_grad=False)
        if config.fp8_weights:
            self.exp_up_scale_inv = nn.Parameter(torch.ones(e, dtype=torch.float32), requires_grad=False)
            self.exp_down_scale_inv = nn.Parameter(torch.ones(e, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("exp_up_scale_inv", None)
            self.register_parameter("exp_down_scale_inv", None)

    def _expert_w(self, idx: int, dtype: torch.dtype):
        if self.fp8:
            wu8 = self.exp_up.view(torch.uint8)[idx].view(torch.float8_e4m3fn)
            wd8 = self.exp_down.view(torch.uint8)[idx].view(torch.float8_e4m3fn)
            wu = wu8.to(torch.float32) * self.exp_up_scale_inv[idx]
            wd = wd8.to(torch.float32) * self.exp_down_scale_inv[idx]
            return wu.to(dtype), wd.to(dtype)
        return self.exp_up[idx].to(dtype), self.exp_down[idx].to(dtype)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d = h.shape
        dtype = h.dtype
        # Shared expert (always SwiGLU)
        sh_g, sh_u = self.sh_w13(h).chunk(2, dim=-1)
        out = self.sh_w2(F.silu(sh_g) * sh_u)

        # Router: sigmoid(logits) + expert_bias top-k, normalized unbiased sigmoid gates
        x_flat = h.reshape(-1, d)
        logits = F.linear(x_flat.float(), self.router.weight.float())
        scores = torch.sigmoid(logits)
        sel = scores + self.expert_bias.float()
        topk_idx = torch.topk(sel, k=self.top_k, dim=-1).indices
        topk_raw = scores.gather(-1, topk_idx)
        topk_gates = (topk_raw / (topk_raw.sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)

        routed = torch.zeros_like(x_flat)
        active_experts = topk_idx.unique().tolist()
        for e_id in active_experts:
            tok_mask = (topk_idx == e_id)
            tok_pos, slot_pos = torch.where(tok_mask)
            if tok_pos.numel() == 0:
                continue
            xe = x_flat[tok_pos]
            wu, wd = self._expert_w(e_id, dtype)
            gu = F.linear(xe, wu)
            if self.relu2:
                z = F.relu(gu).pow(2)
            else:
                gm, um = gu.chunk(2, dim=-1)
                z = F.silu(gm) * um
            ye = F.linear(z, wd)
            ge = topk_gates[tok_pos, slot_pos].unsqueeze(-1)
            routed.index_add_(0, tok_pos, ye * ge)
        return out + routed.view(bsz, seqlen, d)


class YunagiLayer(nn.Module):
    def __init__(self, config: YunagiConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        d = config.hidden_size
        h = config.num_attention_heads
        self.h = h
        self.hd = config.head_dim
        self.eps = config.rms_norm_eps

        if not config.sota_arch:
            self.n1 = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))
            self.n2 = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))
            if config.v_resid and layer_idx > 0:
                self.v_lam = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        else:
            self.resid_lam = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
            self.x0_lam = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            n_unet = (config.num_hidden_layers // 2 - 1) if (config.use_unet and config.num_hidden_layers >= 4) else 0
            if n_unet > 0 and (config.num_hidden_layers - 1 - n_unet) <= layer_idx <= (config.num_hidden_layers - 2):
                self.skip_lam = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            if config.v_resid and layer_idx > 0:
                self.v_gate = nn.Parameter(torch.zeros((h, 33), dtype=torch.bfloat16))
            if config.use_ogate:
                self.o_gate = nn.Parameter(torch.zeros((h, 33), dtype=torch.bfloat16))

        self.wqkv = YunagiLinear(d, 3 * d, fp8=config.fp8_weights)
        self.wo = YunagiLinear(d, d, fp8=config.fp8_weights)
        if config.num_experts > 0:
            self.moe = YunagiMoE(config)
            self.w13 = None
            self.w2 = None
        else:
            self.moe = None
            w13_out = config.intermediate_size if config.relu2 else 2 * config.intermediate_size
            self.w13 = YunagiLinear(d, w13_out, fp8=config.fp8_weights)
            self.w2 = YunagiLinear(config.intermediate_size, d, fp8=config.fp8_weights)

        self.engram = YunagiEngram(config, layer_idx) if (config.engram and layer_idx in config.engram_layers) else None


class YunagiModel(nn.Module):
    def __init__(self, config: YunagiConfig):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, d, dtype=torch.bfloat16)
        if config.sota_arch:
            self.smear_w = nn.Parameter(torch.zeros(24, dtype=torch.bfloat16))
            self.smear_lam = nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            self.backout_lam = nn.Parameter(torch.tensor([0.2], dtype=torch.bfloat16))
        else:
            self.norm_f = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))
        self.layers = nn.ModuleList([YunagiLayer(config, i) for i in range(config.num_hidden_layers)])
        self._inv_freq_cache = None

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        if self._inv_freq_cache is None or self._inv_freq_cache.device != device:
            self._inv_freq_cache = self.config.rope_theta ** (
                -torch.arange(0, self.config.head_dim, 2, device=device, dtype=torch.float32) / self.config.head_dim
            )
        return self._inv_freq_cache

    def _rope(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        # x: [B, T, H, HD], interleaved pairs
        t = x.shape[1]
        pos = torch.arange(start_pos, start_pos + t, device=x.device, dtype=torch.float32)
        ang = torch.outer(pos, self._get_inv_freq(x.device))
        cs = torch.cos(ang).view(1, t, 1, -1).to(x.dtype)
        sn = torch.sin(ang).view(1, t, 1, -1).to(x.dtype)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x0 * cs - x1 * sn, x0 * sn + x1 * cs], dim=-1).flatten(-2)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = False,
    ):
        cfg = self.config
        bsz, seqlen = input_ids.shape
        dtype = self.embed_tokens.weight.dtype

        # Support both transformers DynamicCache (v4/v5 model.generate) and plain dict cache
        is_hf_cache = past_key_values is not None and hasattr(past_key_values, "get_seq_length")
        if past_key_values is None:
            start_pos = 0
            y_state = None
        elif is_hf_cache:
            start_pos = past_key_values.get_seq_length()
            y_state = getattr(past_key_values, "_yunagi_state", None)
            if start_pos == 0:
                y_state = None
        else:
            start_pos = past_key_values["pos"]
            y_state = past_key_values

        x_emb = self.embed_tokens(input_ids).to(dtype)
        if cfg.sota_arch:
            x = _rmsnorm(x_emb, cfg.rms_norm_eps)
            prev_x = None if y_state is None else y_state["prev_x"]
            sw = self.smear_w.to(dtype)
            sl = self.smear_lam.float().item()
            if seqlen == 1 and prev_x is not None:
                g = sl * torch.sigmoid(x[:, :, :24].float() @ sw.float()).to(dtype)
                x0 = x + g.unsqueeze(-1) * prev_x
            else:
                x0 = x.clone()
                if prev_x is not None:
                    g0 = sl * torch.sigmoid(x[:, :1, :24].float() @ sw.float()).to(dtype)
                    x0[:, :1] = x[:, :1] + g0.unsqueeze(-1) * prev_x
                if seqlen > 1:
                    g = sl * torch.sigmoid(x[:, 1:, :24].float() @ sw.float()).to(dtype)
                    x0[:, 1:] = x[:, 1:] + g.unsqueeze(-1) * x[:, :-1]
            new_prev_x = x[:, -1:, :].detach()
        else:
            x0 = x_emb
            new_prev_x = None

        prev_t1 = None if y_state is None else y_state["t1"]
        prev_t2 = None if y_state is None else y_state["t2"]
        if seqlen >= 2:
            new_t1 = input_ids[:, -1].detach()
            new_t2 = input_ids[:, -2].detach()
        else:
            new_t1 = input_ids[:, -1].detach()
            new_t2 = prev_t1 if prev_t1 is not None else torch.zeros(bsz, dtype=torch.long, device=input_ids.device)

        h = x0
        v0 = None
        x_in_hist: List[Optional[torch.Tensor]] = [None] * cfg.num_hidden_layers
        x_bo = None
        n_unet = (cfg.num_hidden_layers // 2 - 1) if (cfg.sota_arch and cfg.use_unet and cfg.num_hidden_layers >= 4) else 0
        bo_layer = cfg.num_hidden_layers // 2
        scale = (cfg.attn_scale_mult if cfg.sota_arch else 1.0) / math.sqrt(cfg.head_dim)

        new_k_cache: List[torch.Tensor] = []
        new_v_cache: List[torch.Tensor] = []
        new_eng_hist: dict = {}

        for li, layer in enumerate(self.layers):
            if cfg.sota_arch:
                rl = max(float(layer.resid_lam.float().item()), 0.1)
                xl = float(layer.x0_lam.float().item())
                if n_unet > 0 and (cfg.num_hidden_layers - 1 - n_unet) <= li <= (cfg.num_hidden_layers - 2):
                    src = cfg.num_hidden_layers - 1 - li
                    sl_u = float(layer.skip_lam.float().item())
                    h = rl * h + xl * x0 + sl_u * x_in_hist[src]
                else:
                    h = rl * h + xl * x0

            if layer.engram is not None:
                vh = None if y_state is None else y_state["eng_hist"].get(li)
                h, new_vh = layer.engram(h, input_ids, prev_t1, prev_t2, vh)
                new_eng_hist[li] = new_vh

            x_in_hist[li] = h
            h_n1 = _rmsnorm(h, cfg.rms_norm_eps) if cfg.sota_arch else (_rmsnorm(h, cfg.rms_norm_eps) * layer.n1.to(dtype))

            qkv = layer.wqkv(h_n1)
            q, k, v = qkv.split(cfg.hidden_size, dim=-1)
            q = q.view(bsz, seqlen, cfg.num_attention_heads, cfg.head_dim)
            k = k.view(bsz, seqlen, cfg.num_attention_heads, cfg.head_dim)
            v = v.view(bsz, seqlen, cfg.num_attention_heads, cfg.head_dim)

            q = self._rope(q, start_pos)
            k = self._rope(k, start_pos)
            if cfg.qk_norm:
                q = _rmsnorm(q, cfg.rms_norm_eps)
                k = _rmsnorm(k, cfg.rms_norm_eps)

            if li == 0:
                v0 = v
            elif cfg.v_resid:
                if cfg.sota_arch:
                    vg = layer.v_gate.float()
                    lam = torch.sigmoid(h_n1[:, :, :32].float() @ vg[:, :32].t() + vg[:, 32]).to(dtype)
                    v = (1.0 - lam.unsqueeze(-1)) * v + lam.unsqueeze(-1) * v0
                else:
                    lam = torch.sigmoid(layer.v_lam.float()).to(dtype)
                    v = (1.0 - lam) * v + lam * v0

            qh = q.transpose(1, 2)  # [B, H, T, HD]
            kh = k.transpose(1, 2)
            vh = v.transpose(1, 2)
            if is_hf_cache:
                kh, vh = past_key_values.update(kh, vh, li)
            elif past_key_values is not None:
                kh = torch.cat([past_key_values["k"][li], kh], dim=2)
                vh = torch.cat([past_key_values["v"][li], vh], dim=2)
            if use_cache and not is_hf_cache:
                new_k_cache.append(kh)
                new_v_cache.append(vh)

            total_len = kh.shape[2]
            if seqlen == 1:
                att = (qh.float() @ kh.float().transpose(-2, -1)) * scale
                att = F.softmax(att, dim=-1).to(dtype)
                out = (att @ vh).transpose(1, 2)
            else:
                att = (qh.float() @ kh.float().transpose(-2, -1)) * scale
                mask = torch.triu(
                    torch.full((seqlen, total_len), float("-inf"), device=h.device, dtype=torch.float32),
                    diagonal=total_len - seqlen + 1,
                )
                att = F.softmax(att + mask, dim=-1).to(dtype)
                out = (att @ vh).transpose(1, 2)

            if cfg.sota_arch and cfg.use_ogate:
                og = layer.o_gate.float()
                g_o = (2.0 * torch.sigmoid(h_n1[:, :, :32].float() @ og[:, :32].t() + og[:, 32])).to(dtype)
                out = out * g_o.unsqueeze(-1)
            out = out.reshape(bsz, seqlen, cfg.hidden_size)
            x_mid = h + layer.wo(out)

            h_n2 = _rmsnorm(x_mid, cfg.rms_norm_eps) if cfg.sota_arch else (_rmsnorm(x_mid, cfg.rms_norm_eps) * layer.n2.to(dtype))
            if layer.moe is not None:
                h = x_mid + layer.moe(h_n2)
            else:
                if cfg.relu2:
                    z = F.relu(layer.w13(h_n2)).pow(2)
                else:
                    g_up = layer.w13(h_n2)
                    g_m, u_m = g_up.chunk(2, dim=-1)
                    z = F.silu(g_m) * u_m
                h = x_mid + layer.w2(z)

            if cfg.sota_arch and li == bo_layer:
                x_bo = h

        if cfg.sota_arch:
            h = h - float(self.backout_lam.float().item()) * x_bo
            h = _rmsnorm(h, cfg.rms_norm_eps)
        else:
            h = _rmsnorm(h, cfg.rms_norm_eps) * self.norm_f.to(dtype)

        next_cache = None
        if use_cache:
            state_dict = {
                "pos": start_pos + seqlen,
                "prev_x": new_prev_x,
                "t1": new_t1,
                "t2": new_t2,
                "eng_hist": new_eng_hist,
            }
            if is_hf_cache:
                past_key_values._yunagi_state = state_dict
                next_cache = past_key_values
            else:
                state_dict["k"] = new_k_cache
                state_dict["v"] = new_v_cache
                next_cache = state_dict
        return h, next_cache


class YunagiForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = YunagiConfig
    base_model_prefix = "model"
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: YunagiConfig):
        super().__init__(config)
        self.model = YunagiModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=config.use_lm_bias, dtype=torch.bfloat16)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
        has_past = past_key_values is not None and (
            past_key_values.get_seq_length() > 0 if hasattr(past_key_values, "get_seq_length") else True
        )
        if has_past:
            input_ids = input_ids[:, -1:]
        return {"input_ids": input_ids, "past_key_values": past_key_values, "use_cache": kwargs.get("use_cache", True)}

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[dict] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        use_cache = True if use_cache is None else use_cache
        hidden, next_cache = self.model(input_ids, past_key_values=past_key_values, use_cache=use_cache)
        logits = self.lm_head(hidden).float()
        if self.config.logit_softcap and self.config.logit_softcap > 0:
            sc = float(self.config.logit_softcap)
            logits = sc * torch.tanh(logits / sc)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1), ignore_index=-100)

        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=next_cache)
'''


# ============================================================================
# 5. Main Export Pipeline
# ============================================================================
def export_to_hf(ckpt_path: str, conf_path: str, tok_path: str, out_dir: str, dtype: str = "bf16"):
    cfg = load_yunagi_conf(conf_path)
    raw = load_yunagi_weights(ckpt_path)

    d, l, h, hd, d_ff, vocab = cfg["d"], cfg["layers"], cfg["heads"], cfg["hd"], cfg["d_ff"], cfg["vocab"]
    n_exp, top_k, d_exp, d_sh = cfg["n_experts"], cfg["top_k"], cfg["d_exp"], cfg["d_shared"]
    is_fp8 = dtype.lower() == "fp8"
    assert dtype.lower() in ("bf16", "fp8"), f"Unsupported --dtype {dtype} (use bf16 or fp8)"

    sd: dict[str, torch.Tensor] = {}

    def put_linear(hf_prefix: str, w_1d: torch.Tensor, rows: int, cols: int):
        w2d = w_1d.view(rows, cols).contiguous()
        if is_fp8:
            q, s = quantize_fp8_e4m3(w2d)
            sd[f"{hf_prefix}.weight"] = q
            sd[f"{hf_prefix}.weight_scale_inv"] = s
        else:
            sd[f"{hf_prefix}.weight"] = w2d

    # Embeddings & LM head (always BF16 for clean logit precision)
    emb = raw["embed"].view(vocab, d).contiguous()
    sd["model.embed_tokens.weight"] = emb
    if not cfg["tied_embed"] and "lm_head" in raw:
        sd["lm_head.weight"] = raw["lm_head"].view(vocab, d).contiguous()
    elif not cfg["tied_embed"]:
        sd["lm_head.weight"] = emb.clone()
    if cfg["use_lm_bias"] and "lm_bias" in raw:
        sd["lm_head.bias"] = raw["lm_bias"].view(vocab).contiguous()

    if cfg["sota_arch"]:
        sd["model.smear_w"] = raw["smear_w"].view(24).contiguous()
        sd["model.smear_lam"] = raw["smear_lam"].view(1).contiguous()
        sd["model.backout_lam"] = raw["backout_lam"].view(1).contiguous()
    else:
        sd["model.norm_f"] = raw["norm_f"].view(d).contiguous()

    engram_layers_found = []
    engram_primes_found = None

    def _is_prime_local(n: int) -> bool:
        if n < 2: return False
        if n % 2 == 0: return n == 2
        if n % 3 == 0: return n == 3
        k = 5
        while k * k <= n:
            if n % k == 0 or n % (k + 2) == 0: return False
            k += 6
        return True

    def _solve_engram_primes(total_rows: int, heads_per_order: int) -> list[int]:
        """Recover exact 2:3 bigram/trigram prime bucket sizes summing to total_rows (matches engram.rs)."""
        def _next_dp(n: int, used: set) -> int:
            n = max(n, 101)
            if n % 2 == 0: n += 1
            while True:
                if _is_prime_local(n) and n not in used: return n
                n += 2

        def _try_target(tr: int) -> list[int]:
            bi = max((tr * 2) // (5 * heads_per_order), 1024)
            tri = max((tr * 3) // (5 * heads_per_order), 1024)
            used, out = set(), []
            for want in (bi, tri):
                for _ in range(heads_per_order):
                    p = _next_dp(want, used)
                    used.add(p)
                    out.append(p)
            return out

        # Search downward from total_rows (primes only round up from target_rows)
        for tr in range(total_rows, max(total_rows - 4000, 1), -1):
            ps = _try_target(tr)
            if sum(ps) == total_rows:
                return ps
        raise RuntimeError(f"Could not recover 2:3 Engram primes summing to {total_rows} (heads_per_order={heads_per_order})")
    for li in range(l):
        p = f"model.layers.{li}"
        if cfg["sota_arch"]:
            sd[f"{p}.resid_lam"] = raw[f"l{li}.resid_lam"].view(1).contiguous()
            sd[f"{p}.x0_lam"] = raw[f"l{li}.x0_lam"].view(1).contiguous()
            if f"l{li}.skip_lam" in raw:
                sd[f"{p}.skip_lam"] = raw[f"l{li}.skip_lam"].view(1).contiguous()
            if f"l{li}.v_gate" in raw:
                sd[f"{p}.v_gate"] = raw[f"l{li}.v_gate"].view(h, 33).contiguous()
            if f"l{li}.o_gate" in raw:
                sd[f"{p}.o_gate"] = raw[f"l{li}.o_gate"].view(h, 33).contiguous()
        else:
            sd[f"{p}.n1"] = raw[f"l{li}.n1"].view(d).contiguous()
            sd[f"{p}.n2"] = raw[f"l{li}.n2"].view(d).contiguous()
            if f"l{li}.v_lam" in raw:
                sd[f"{p}.v_lam"] = raw[f"l{li}.v_lam"].view(1).contiguous()

        put_linear(f"{p}.wqkv", raw[f"l{li}.wqkv"], 3 * d, d)
        put_linear(f"{p}.wo", raw[f"l{li}.wo"], d, d)
        if n_exp > 0:
            sd[f"{p}.moe.router.weight"] = raw[f"l{li}.router"].view(n_exp, d).contiguous()
            eb = raw.get(f"l{li}.expert_bias")
            sd[f"{p}.moe.expert_bias"] = (
                eb.float().view(n_exp).contiguous() if eb is not None else torch.zeros(n_exp, dtype=torch.float32)
            )
            put_linear(f"{p}.moe.sh_w13", raw[f"l{li}.sh_w13"], 2 * d_sh, d)
            put_linear(f"{p}.moe.sh_w2", raw[f"l{li}.sh_w2"], d, d_sh)

            up_rows = d_exp if cfg["relu2"] else 2 * d_exp
            for tag, r_dim, c_dim in (("exp_up", up_rows, d), ("exp_down", d, d_exp)):
                wt = raw[f"l{li}.{tag}"]
                sc = raw.get(f"l{li}.{tag}.sc")
                if wt.dtype == torch.float8_e4m3fn and sc is not None:
                    w3d = wt.view(n_exp, r_dim, c_dim).contiguous()
                    s1d = sc.float().view(n_exp).contiguous()
                    if is_fp8:
                        sd[f"{p}.moe.{tag}"] = w3d
                        sd[f"{p}.moe.{tag}_scale_inv"] = s1d
                    else:
                        sd[f"{p}.moe.{tag}"] = (w3d.float() * s1d.view(n_exp, 1, 1)).to(torch.bfloat16).contiguous()
                else:
                    w3d = wt.view(n_exp, r_dim, c_dim).contiguous()
                    if is_fp8:
                        q, s = quantize_fp8_e4m3_per_expert(w3d)
                        sd[f"{p}.moe.{tag}"] = q
                        sd[f"{p}.moe.{tag}_scale_inv"] = s
                    else:
                        sd[f"{p}.moe.{tag}"] = w3d
        else:
            w13_rows = d_ff if cfg["relu2"] else 2 * d_ff
            put_linear(f"{p}.w13", raw[f"l{li}.w13"], w13_rows, d)
            put_linear(f"{p}.w2", raw[f"l{li}.w2"], d, d_ff)

        if f"l{li}.eng_table" in raw:
            engram_layers_found.append(li)
            d_mem = 2 * cfg["engram_heads"] * cfg["engram_dhead"]
            tbl_1d = raw[f"l{li}.eng_table"]
            total_rows = tbl_1d.numel() // cfg["engram_dhead"]
            if engram_primes_found is None:
                engram_primes_found = _solve_engram_primes(total_rows, cfg["engram_heads"])
            tbl_2d = tbl_1d.view(total_rows, cfg["engram_dhead"]).contiguous()
            if is_fp8:
                q_t, s_t = quantize_fp8_e4m3(tbl_2d)
                sd[f"{p}.engram.table"] = q_t
                sd[f"{p}.engram.table_scale_inv"] = s_t
            else:
                sd[f"{p}.engram.table"] = tbl_2d
            put_linear(f"{p}.engram.wk", raw[f"l{li}.eng_wk"], d, d_mem)
            put_linear(f"{p}.engram.wv", raw[f"l{li}.eng_wv"], d, d_mem)
            sd[f"{p}.engram.w_conv"] = raw[f"l{li}.eng_wconv"].view(4, d).contiguous()

    os.makedirs(out_dir, exist_ok=True)
    sf_path = os.path.join(out_dir, "model.safetensors")
    save_file(sd, sf_path, metadata={"format": "pt", "engine": "yunagi"})

    has_engram = len(engram_layers_found) > 0
    has_unet = any(f"l{li}.skip_lam" in raw for li in range(l))
    has_ogate = any(f"l{li}.o_gate" in raw for li in range(l))
    hf_cfg = {
        "architectures": ["YunagiForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_yunagi.YunagiConfig",
            "AutoModelForCausalLM": "modeling_yunagi.YunagiForCausalLM",
        },
        "model_type": "yunagi",
        "vocab_size": vocab,
        "hidden_size": d,
        "num_hidden_layers": l,
        "num_attention_heads": h,
        "head_dim": hd,
        "intermediate_size": d_ff,
        "num_experts": n_exp,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": d_exp,
        "shared_intermediate_size": d_sh,
        "max_position_embeddings": max(cfg["seq_len"], 2048),
        "tie_word_embeddings": cfg["tied_embed"],
        "rms_norm_eps": 1e-6,
        "rope_theta": 100000.0 if cfg["sota_arch"] else 10000.0,
        "qk_norm": cfg["qk_norm"],
        "v_resid": cfg["v_resid"],
        "sota_arch": cfg["sota_arch"],
        "use_ogate": has_ogate,
        "use_unet": has_unet,
        "relu2": cfg["relu2"],
        "attn_scale_mult": 1.44 if cfg["sota_arch"] else 1.0,
        "logit_softcap": cfg["softcap"],
        "use_lm_bias": cfg["use_lm_bias"],
        "engram": has_engram,
        "engram_layers": engram_layers_found,
        "engram_params": (sum(engram_primes_found) * cfg["engram_dhead"] * len(engram_layers_found)) if has_engram else 0,
        "engram_heads": cfg["engram_heads"],
        "engram_dhead": cfg["engram_dhead"],
        "engram_primes": engram_primes_found if has_engram else [],
        "engram_seed": cfg["seed"],
        "engram_conv_kernel": 4,
        "engram_conv_dilation": 3,
        "fp8_weights": is_fp8,
        "torch_dtype": "bfloat16",
        "eos_token_id": 0,
        "pad_token_id": 1,
        "bos_token_id": 0,
    }
    if is_fp8:
        hf_cfg["fp8_format"] = "float8_e4m3fn"
        hf_cfg["fp8_scheme"] = "per_tensor_weight_scale_inv"

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(hf_cfg, f, indent=2)
    with open(os.path.join(out_dir, "configuration_yunagi.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(CONFIGURATION_PY)
    with open(os.path.join(out_dir, "modeling_yunagi.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(MODELING_PY)

    # Copy tokenizer + write standard HF tokenizer_config.json & special_tokens_map.json
    if tok_path and os.path.exists(tok_path):
        shutil.copyfile(tok_path, os.path.join(out_dir, "tokenizer.json"))
        tok_cfg = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "eos_token": "<eos>",
            "pad_token": "<pad>",
            "bos_token": "<eos>",
            "unk_token": "<unk>",
            "clean_up_tokenization_spaces": False,
            "model_max_length": max(cfg["seq_len"], 2048),
            "chat_template": (
                "{% for message in messages %}"
                "{% if message['role'] == 'user' %}User: {{ message['content'] }}\n"
                "{% elif message['role'] == 'assistant' %}Assistant: {{ message['content'] }}"
                "{% if not loop.last %}\n{% else %}<eos>{% endif %}"
                "{% endif %}{% endfor %}"
                "{% if add_generation_prompt %}Assistant:{% endif %}"
            ),
        }
        with open(os.path.join(out_dir, "tokenizer_config.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(tok_cfg, f, indent=2)
        with open(os.path.join(out_dir, "special_tokens_map.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"eos_token": "<eos>", "pad_token": "<pad>", "bos_token": "<eos>", "unk_token": "<unk>"}, f, indent=2)

    total_params = sum(t.numel() for k, t in sd.items() if not k.endswith("_scale_inv"))
    sf_mb = os.path.getsize(sf_path) / (1024 * 1024)
    readme = f"""---
license: mit
library_name: transformers
tags:
- yunagi
- causal-lm
{"- engram" if has_engram else ""}
{"- fp8" if is_fp8 else "- bfloat16"}
---

# {cfg["name"]} ({dtype.upper()})

Trained from scratch with [Yunagi](https://github.com/raspy135/Yunagi) — an experimental, memory-efficient Rust + CUDA LLM pretraining engine.

- **Parameters:** `{total_params / 1e6:.2f}M` total ({f"incl. `{cfg['engram_params']/1e6:.0f}M` Engram at layers {engram_layers_found}" if has_engram else "dense"})
- **Precision:** `{dtype.upper()}` (`model.safetensors`, `{sf_mb:.1f} MiB`)
- **Architecture:** `d={d}`, `L={l}`, `H={h}`, `hd={hd}`, `d_ff={d_ff}`, `vocab={vocab}`, `sota_arch={cfg["sota_arch"]}`, `relu2={cfg["relu2"]}`

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{out_dir}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)

prompt = "User: Tell me a short bedtime story about a curious cat.\\nAssistant:"
ids = tok(prompt, return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=100, do_sample=True, temperature=0.7, top_p=0.9)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```
"""
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(readme)

    print(f"Exported {len(sd)} tensors ({total_params/1e6:.2f}M params, {sf_mb:.1f} MiB {dtype.upper()}) -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Export Yunagi TSKI/TSK2 checkpoint to HuggingFace safetensors repo")
    ap.add_argument("--ckpt", required=True, help="Path to Yunagi .bin (TSKI v1) or .tsk2 (TSK2 v2) checkpoint")
    ap.add_argument("--config", required=True, help="Path to Yunagi model .conf file")
    ap.add_argument("--tok", default="data/bpe_32k.json", help="Path to tokenizer JSON")
    ap.add_argument("--out", required=True, help="Output HuggingFace repo directory")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp8"], help="Export weight dtype (bf16 or fp8)")
    args = ap.parse_args()
    export_to_hf(args.ckpt, args.config, args.tok, args.out, args.dtype)


if __name__ == "__main__":
    main()
