# Yunagi Inference Specification (Dense, MoE & Optional Engram)

This document defines the exact HuggingFace `safetensors` + `config.json` contract emitted by [`scripts/export_hf.py`](../scripts/export_hf.py) (`model_type: "yunagi"`) for implementing native inference in **SmallTide** (or any C++/CUDA/Rust inference engine).

Reference PyTorch implementation: generated alongside every export as `modeling_yunagi.py` (verified to `cos = 0.999995` against Yunagi CUDA forward and `kv_diff = 0.000000` across BF16 & native FP8 Dense, MoE, and Engram).

---

## 1. `config.json` Schema (`model_type = "yunagi"`)

```json
{
  "model_type": "yunagi",
  "vocab_size": 32768,
  "hidden_size": 768,
  "num_hidden_layers": 12,
  "num_attention_heads": 12,
  "head_dim": 64,
  "intermediate_size": 3072,
  "num_experts": 0,
  "num_experts_per_tok": 0,
  "moe_intermediate_size": 0,
  "shared_intermediate_size": 0,
  "max_position_embeddings": 2048,
  "tie_word_embeddings": false,
  "rms_norm_eps": 1e-6,
  "rope_theta": 100000.0,
  "qk_norm": true,
  "v_resid": true,
  "sota_arch": true,
  "use_ogate": true,
  "use_unet": true,
  "relu2": true,
  "attn_scale_mult": 1.44,
  "logit_softcap": 15.0,
  "use_lm_bias": false,
  "engram": false,
  "engram_layers": [2],
  "engram_heads": 4,
  "engram_dhead": 64,
  "engram_primes": [25013, ...],
  "engram_seed": 12345,
  "engram_conv_kernel": 4,
  "engram_conv_dilation": 3,
  "fp8_weights": false,
  "eos_token_id": 0,
  "pad_token_id": 1
}
```

- **Dense vs. MoE:** `num_experts == 0` → Dense MLP (`w13`, `w2`); `num_experts > 0` → MoE (`moe.*`).
- **FP8 Dequantization (`fp8_weights == true`):**
  - Linear weights (`wqkv`, `wo`, `w13`, `w2`, `moe.sh_w13`, `moe.sh_w2`, `engram.wk`, `engram.wv`): `float8_e4m3fn` tensor `*.weight` + scalar `float32` `*.weight_scale_inv`, where `W ≈ weight.float() * weight_scale_inv`.
  - Stacked MoE experts (`moe.exp_up`, `moe.exp_down`): `float8_e4m3fn` `[E, R, C]` + per-expert `float32` `[E]` `*_scale_inv`, where `W[e] ≈ exp[e].float() * scale_inv[e]`.
  - Engram table (`engram.table`): `float8_e4m3fn` `[total_rows, d_head]` + scalar `float32` `engram.table_scale_inv`.
  - Embeddings, `lm_head`, `router`, gates, conv weights, norms, and lambdas are always `BF16` (or `F32` for `expert_bias`).

---

## 2. Tensor Layout (`model.safetensors`)

Let `D = hidden_size`, `H = num_attention_heads`, `HD = head_dim`, `L = num_hidden_layers`, `V = vocab_size`, `E = num_experts`.

### Top-Level Tensors
| Tensor Name | Shape | Dtype | Condition |
|---|---|---|---|
| `model.embed_tokens.weight` | `[V, D]` | `BF16` | Always |
| `lm_head.weight` | `[V, D]` | `BF16` | `!tie_word_embeddings` |
| `lm_head.bias` | `[V]` | `BF16` | `use_lm_bias` |
| `model.smear_w` | `[24]` | `BF16` | `sota_arch` |
| `model.smear_lam` | `[1]` | `BF16` | `sota_arch` |
| `model.backout_lam` | `[1]` | `BF16` | `sota_arch` |
| `model.norm_f` | `[D]` | `BF16` | `!sota_arch` |

### Per-Layer Tensors (`p = model.layers.{i}`, `i = 0..L-1`)
| Tensor Name | Shape | Dtype | Condition |
|---|---|---|---|
| `{p}.wqkv.weight` | `[3*D, D]` | `BF16` / `F8_E4M3` | Always (`[Q; K; V]` along dim 0) |
| `{p}.wo.weight` | `[D, D]` | `BF16` / `F8_E4M3` | Always |
| `{p}.resid_lam`, `{p}.x0_lam` | `[1]` | `BF16` | `sota_arch` |
| `{p}.skip_lam` | `[1]` | `BF16` | `sota_arch && use_unet` on decoder layers `L - 1 - n_unet .. L - 2` (`n_unet = L/2 - 1`) |
| `{p}.v_gate` | `[H, 33]` | `BF16` | `sota_arch && v_resid && i > 0` (`[:, :32]` weight + `[:, 32]` bias) |
| `{p}.o_gate` | `[H, 33]` | `BF16` | `sota_arch && use_ogate` (`[:, :32]` weight + `[:, 32]` bias) |
| `{p}.n1`, `{p}.n2` | `[D]` | `BF16` | `!sota_arch` |
| `{p}.v_lam` | `[1]` | `BF16` | `!sota_arch && v_resid && i > 0` |
| **Dense FFN (`E == 0`)** | | | |
| `{p}.w13.weight` | `[d_ff, D]` or `[2*d_ff, D]` | `BF16` / `F8_E4M3` | `d_ff` if `relu2`, else `2*d_ff` (`[gate; up]` SwiGLU) |
| `{p}.w2.weight` | `[D, d_ff]` | `BF16` / `F8_E4M3` | `E == 0` |
| **MoE FFN (`E > 0`)** | | | |
| `{p}.moe.router.weight` | `[E, D]` | `BF16` | `E > 0` |
| `{p}.moe.expert_bias` | `[E]` | `F32` | `E > 0` |
| `{p}.moe.sh_w13.weight` | `[2*d_sh, D]` | `BF16` / `F8_E4M3` | `E > 0` (always SwiGLU) |
| `{p}.moe.sh_w2.weight` | `[D, d_sh]` | `BF16` / `F8_E4M3` | `E > 0` |
| `{p}.moe.exp_up` | `[E, up_rows, D]` | `BF16` / `F8_E4M3` | `up_rows = d_exp` if `relu2` else `2*d_exp` (+ `exp_up_scale_inv [E]` if FP8) |
| `{p}.moe.exp_down` | `[E, D, d_exp]` | `BF16` / `F8_E4M3` | `E > 0` (+ `exp_down_scale_inv [E]` if FP8) |
| **Optional Engram (`i in engram_layers`)** | | | |
| `{p}.engram.table` | `[sum(engram_primes), d_head]` | `BF16` / `F8_E4M3` | `engram` (+ `table_scale_inv` if FP8; can stay mmap'd in RAM/SSD!) |
| `{p}.engram.wk.weight` | `[D, d_mem]` | `BF16` / `F8_E4M3` | `d_mem = 2 * engram_heads * d_head` |
| `{p}.engram.wv.weight` | `[D, d_mem]` | `BF16` / `F8_E4M3` | `engram` |
| `{p}.engram.w_conv` | `[4, D]` | `BF16` | `engram` (causal dilated depthwise conv1d, `dil = 3`) |

---

## 3. Exact Decode Forward Math & Persistent States

### Decode States to Maintain Per Sequence
1. **Standard KV Cache:** `K_cache[L]`, `V_cache[L]` of shape `[H, seq_pos, HD]`.
2. **`smear` 1-token state** (if `sota_arch`): `prev_x [D]` (last token's post-RMSNorm embedding; `None` at `pos == 0`).
3. **Optional Engram rolling state** (if `engram`):
   - Previous two token IDs `prev_t1`, `prev_t2` (initialized to `0`).
   - Per Engram layer: `vnorm_hist [9, D]` (rolling buffer of the last `(ksz - 1) * dil = 9` normalized `v_tilde` vectors).

*(Note: `v0`, `x0`, `x_in_hist` for U-Net, and `x_bo` for backout are strictly **within the current forward step** — they do NOT need to be cached across tokens!)*

### Token Step Forward (`pos`, token ID `tok`)
```text
1. Embed + Smear (if sota_arch):
   x = RMSNorm(embed[tok])                          # parameterless, eps = 1e-6
   if prev_x exists:
       g = smear_lam * sigmoid(dot(x[:24], smear_w))
       x0 = x + g * prev_x
   else:
       x0 = x
   prev_x = x                                       # update 1-token state
   h = x0

2. For layer i = 0 .. L-1:
   a. Residual mixing (if sota_arch):
      rl = max(resid_lam, 0.1)
      if i has skip_lam:                            # src = L - 1 - i
          h = rl * h + x0_lam * x0 + skip_lam * x_in_hist[src]
      else:
          h = rl * h + x0_lam * x0

   b. Optional Engram (if i in engram_layers):
      Look up 2*engram_heads rows using splitmix64 prime hashes of (tok, prev_t1, prev_t2)
      -> concat e_t [d_mem]
      k_e = wk(e_t), v_e = wv(e_t)
      alpha = sigmoid(dot(RMSNorm(h), RMSNorm(k_e)) / sqrt(D))
      v_tilde = alpha * v_e
      v_norm = RMSNorm(v_tilde)
      c = w_conv[0]*v_norm + sum_{m=1..3} w_conv[m]*vnorm_hist[t - 3*m]
      h = h + v_tilde + SiLU(c)
      push v_norm into vnorm_hist (keep last 9)

   c. Save x_in_hist[i] = h
      h_n1 = RMSNorm(h)                             # (* n1 if !sota_arch)

   d. Attention:
      q, k, v = split3(wqkv(h_n1))                  # interleaved-pair RoPE (theta = 100000)
      q, k = RoPE_interleaved(q, pos), RoPE_interleaved(k, pos)
      if qk_norm: q, k = RMSNorm_per_head(q), RMSNorm_per_head(k)
      if i == 0:
          v0 = v
      elif v_resid:
          lam[h] = sigmoid(dot(h_n1[:32], v_gate[h, :32]) + v_gate[h, 32])
          v[h] = (1 - lam[h]) * v[h] + lam[h] * v0[h]
      append (k, v) to KV cache[i]
      out = CausalSDPA(q, K_cache[i], V_cache[i], scale = attn_scale_mult / sqrt(HD))
      if sota_arch && use_ogate:
          g_o[h] = 2 * sigmoid(dot(h_n1[:32], o_gate[h, :32]) + o_gate[h, 32])
          out[h] *= g_o[h]
      x_mid = h + wo(out)

   e. FFN (Dense or MoE):
      h_n2 = RMSNorm(x_mid)                         # (* n2 if !sota_arch)
      if E == 0:                                    # Dense
          z = relu(w13(h_n2))^2 if relu2 else SwiGLU(w13(h_n2))
          h = x_mid + w2(z)
      else:                                         # MoE
          sh_out = sh_w2(SwiGLU(sh_w13(h_n2)))
          scores = sigmoid(router(h_n2))            # FP32
          topk_idx = topk(scores + expert_bias, K)
          gates = scores[topk_idx] / (sum(scores[topk_idx]) + 1e-6)
          routed = sum_{k=0..K-1} gates[k] * exp_down[e_k](act(exp_up[e_k](h_n2)))
          h = x_mid + sh_out + routed

   f. If sota_arch && i == L // 2:
          x_bo = h

3. Final Norm & Logits:
   if sota_arch:
       h = RMSNorm(h - backout_lam * x_bo)
   else:
       h = RMSNorm(h) * norm_f
   logits = lm_head(h) (+ lm_bias if use_lm_bias)
   if logit_softcap > 0:
       logits = logit_softcap * tanh(logits / logit_softcap)
```

### Engram Hash Formula (Exact Match to `rust-engine/src/engram.rs`)
For each head `hi = 0 .. 2*engram_heads - 1` (first `engram_heads` are `order = 2`, remaining are `order = 3`):
- Seed chain:
  - `hseed = splitmix64(engram_seed ^ ((layer_idx + 1) * 0x517CC1B727220A95))`
  - For each head in order:
    - `hseed = splitmix64(hseed)`
    - `m0 = splitmix64(hseed) | 1`, `m1 = splitmix64(m0) | 1`, `m2 = splitmix64(m1) | 1`, `xor_seed = splitmix64(m2)`
- Per token `(t0, t1, t2)` with `x_k = (uint64)(t_k + 1)`:
  - `mix = (x0 * m0) ^ (x1 * m1) ^ xor_seed` (`^ (x2 * m2)` if `order == 3`)
  - `mix ^= mix >> 33; mix *= 0xFF51AFD7ED558CCD; mix ^= mix >> 33;`
  - `row = prefix_sum(engram_primes)[hi] + (mix % engram_primes[hi])`
