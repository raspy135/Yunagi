# Yunagi

**An experimental, memory-efficient LLM pretraining engine for consumer GPUs.**

Yunagi is a standalone **Rust + CUDA (`sm_80`–`sm_120`)** pretraining engine with zero Python/PyTorch runtime dependencies and zero `torch.compile` startup overhead. It is built around **Zero-`G` blockwise `int8` Muon** (`3.02 B/p` dense BF16, `2.02 B/p` native FP8-SR MoE experts), **Blackwell `sm_120` NVFP4 MoE experts** (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`), unbiased Philox stochastic rounding, PTX `mma.sync` FlashAttention-2, and a zero-byte-overhead Transformer architecture combining techniques adapted from [`karpathy/nanochat`](https://github.com/karpathy/nanochat) and `modded-nanogpt`.

> **Status:** Research / experimental. Core kernels are verified by 9 built-in CUDA self-tests (`yunagi --self-test`), and 40M-token FineWeb-Edu (dense + NVFP4 MoE), 1.0B-token endurance, and 10.2B-MoE VRAM benchmarks are hardware-measured below. Large-horizon (`200M+` tokens) and multi-billion-parameter convergence scaling are still under active investigation.

---

## Benchmarks (Hardware-Measured)

### 1. Matched 40.0M-Token FineWeb-Edu (`135M` active, `T=512`, `32K` batch, single RTX PRO 6000 Blackwell)

| Engine | Total Params (2D) | 2D Static B/p | Static / Peak VRAM | Train Tok/s | 40M Val PPL | To `50.54` PPL | To `87.82` PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Fused AdamW (BF16 ref) | 135M (85M) | 16.00 | 1.54 / 6.75 GiB | 135.6k | 87.82 | — | 295.1s · 40.0M |
| [`karpathy/nanochat`](https://github.com/karpathy/nanochat) `d12` (FP8 + VE) | 286M (85M) | 12.00 | 2.64 / 10.47 GiB | 204.2k* | 50.54 | 195.9s* · 40.0M | 80.3s* · 16.6M |
| **Yunagi SOTA v4 (FP8, zero VE)** | **135M (85M)** | **3.02** | **0.71 / ~1.65 GiB** | **186.4k** | **49.41** | **200.1s · 37.2M** | **79.9s · 14.9M** |

**Accounting notes:**
- `*nanochat` train times and `204.2k tok/s` exclude its `14.3s` `torch.compile` startup (`190.3k tok/s` wall; `210.2s` wall to `50.54`; `94.6s` wall to `87.82`). Yunagi has zero compile wait (`182.9k` wall incl. 15 evals; `203.7s` wall to `50.54`; `81.4s` wall to `87.82`).
- Running Yunagi with `--no-ogate --no-unet` (SOTA v3) reaches `200.9k tok/s`, `49.91` final PPL, and hits `50.54` in `190.8s` train (`38.3M` tokens).
- `nanochat d12` carries `151M` lookup Value Embedding parameters (`286M` total); Yunagi carries zero Value Embeddings (`135M` total). `40M` tokens (`~0.3 tok/param`) verifies early-to-mid convergence — longer-horizon (`200M+` tokens) scaling against `nanochat`'s Value Embeddings is not yet tested.

### 2. Single-GPU Capacity Without CPU Offloading

Live hardware measurement on **`10.21B-A1.15B` MoE** (`24L, D=2048, E=64 top-4 + shared, T=1024`, activation checkpointing): **`20.14 GiB` static / `23.61 GiB` live peak VRAM** (vs `~59 GiB` for 8-bit AdamW and `~154 GiB` for FP32 AdamW).

| Single GPU | Stock AdamW (`16 B/p`) | 8-bit AdamW (`6 B/p`) | Yunagi Dense (`3.02 B/p`) | Yunagi FP8-SR MoE (`2.02 B/p`, `sm_89+`) |
|---|---|---|---|---|
| **16 GB** (4060 Ti / 5070 Ti) | ~0.8B | ~2.0B | ~4.2B dense | ~6.5B-A0.7B MoE |
| **24 GB** (RTX 4090 · 3090 BF16) | ~1.3B | ~3.3B | ~6.8B dense | **10.2B-A1.15B** (`23.6 GiB` live, 4090+) |
| **32 GB** (RTX 5090) | ~1.8B | ~4.6B | ~9.2B dense | ~14B-A1.5B MoE |
| **96 GB** (RTX PRO 6000) | ~5.5B | ~14B | ~28B dense | ~42B-A4B MoE |

### 3. Blackwell NVFP4 MoE Experts (`sm_120`, Experts-Only)

On Blackwell (`sm_100` / `sm_120`, CUDA 12.8+), `--nvfp4-experts` runs routed MoE expert forward and `dX` GEMMs on native `CUDA_R_4F_E2M1` Tensor Cores (`128×4` swizzled `VEC16_UE4M3` block-16 scaling, 2D `16×16` weight quantization from `2.02 B/p` FP8-SR master weights, unbiased stochastic rounding on `dY`, and `FP8 E5M2×E4M3` `dW`), while keeping attention, shared FFN, router, embeddings, and `lm_head` in FP8/BF16:

| Benchmark (RTX PRO 6000 Blackwell) | FP8 Experts | **NVFP4 Experts** | Delta |
|---|---:|---:|---:|
| **`moe-518m` (`135M` active) — 40.0M FineWeb-Edu Val PPL** | `51.03` | **`50.67`** | **`−0.36 PPL` better** *(lower at all 15 checkpoints)* |
| **`moe-518m` Live Peak VRAM** | `7.95 GiB` | **`7.55 GiB`** | **`−400 MiB`** *(no `z_in_fp8`/`h_fp8` act buffers)* |
| **`moe-10b-coarse` (`10.2B-A1.15B`, `E=32 k=2 d_exp=3072 ReLU²`) Expert Fwd** | `3.49 ms/L` | **`2.19 ms/L`** | **`1.59×` faster** |
| **`moe-10b-coarse` Full `fwd+bwd` (`32K` tok, `grad-ckpt`, cached)** | `1,535.9 ms` | **`1,433.6 ms`** | **`+7.1%` end-to-end** (`~21.7K` tok/s @ 262K batch) |
| **Raw `cublasLt` GEMM (`M=1024, N=3072, K=2048` / `4096×2048×2048`)** | `314 / 670 TF` | **`570 / 1,046 TF`** | **`1.82×` / `1.56×`** |

*Note: NVFP4 Tensor Cores shine on wider coarse experts (`d_exp >= 2048`); on tiny narrow experts (`moe-518m`, `d_exp=512`), `FP8` and `NVFP4` run at similar speed while NVFP4 still improves PPL via finer block-16 scaling + `E5M2` `dW`.*

### 4. Long-Run Stochastic-Rounding Endurance
- **1.00B-token math reasoner (`0.15B`):** `30,518` continuous steps in `3.2 hrs` (`6.2 GiB` peak VRAM) with zero `BF16-SR` / `int8` momentum drift (`14.09 → 10.56` Val PPL, `12.0%` zero-shot greedy exact-match on held-out GSM8K).
- **400M-token FineWeb-Edu (`135M`):** `12,207` continuous steps to `31.01` Val PPL.

An interactive offline HTML report of all charts and tables is included at [docs/showcase.html](docs/showcase.html).

---

## How It Hits `2.02–3.02 B/p`

1. **Zero-`G` backward momentum folding (`−2.0 B/p`):** Each layer's microbatch gradient folds directly into blockwise `int8` momentum and frees its transient scratch buffer immediately — peak gradient memory is 1 layer (`~8 MiB`) instead of the full model.
2. **Single-state blockwise `int8` Muon (`−1.0` to `−7.0 B/p`):** Replaces AdamW's wide-dynamic-range second moment `v` with linear `int8` momentum + factored NorMuon variance (`~0.004 B/p`), 5-step Polar Express orthogonalization, MuonEq row equilibration, and Cautious weight decay.
3. **Unbiased Philox-4×32-7 BF16 & FP8-SR (`−2.0` to `−3.0 B/p`):** Eliminates FP32 master weights and error-feedback buffers; verified unbiased in `--self-test` down to `1/35th` of a single FP8 ULP (`0.96000` vs `0.96000` expected).
4. **Zero-B/p SOTA v4 architecture (`~0.000 B/p` static):** Replaces multi-gigabyte Value Embedding lookup tables with `~18 KB` per-head input-dependent `v_gate` and attention `o_gate` (exact algebraic inversion in backward, zero extra activation memory), symmetric U-Net encoder→decoder skips, `smear_gate`, `resid`/`x0`/`backout` lambdas, `ReLU²` MLP, BF16 `lm_head`, and paired FP8 `E5M2` backward GEMMs.
5. **Pure Rust + multi-arch CUDA:** Hand-written PTX `mma.sync` FlashAttention-2, 8-stream concurrent `cublasLt` FP8 MoE dispatch, optional Expert-Only Dion (`--dion-div`), and `O(1)`-memory Chunked Linear-CE.

---

## Hardware Support

By default, `rust-engine/build.rs` emits a multi-arch fatbin (`sm_80, sm_86, sm_89, sm_90, sm_120` + `compute_120` PTX):

- **Ampere (`sm_80` / `sm_86` — A100, RTX 3090):** Full BF16 Zero-`G` (`3.02 B/p`) + PTX FlashAttention-2. `tm_init()` detects `< sm_89` once and short-circuits FP8 paths cleanly to native BF16 Tensor Cores (zero software-FP8 fallback overhead).
- **Ada / Hopper (`sm_89` / `sm_90` — RTX 4060 Ti, 4090, H100):** Full native FP8 Tensor Cores (`E4M3` fwd / `E5M2` bwd) + `2.02 B/p` native FP8-SR MoE experts.
- **Blackwell (`sm_100` / `sm_120` — RTX 5070 Ti, 5090, PRO 6000, B200; CUDA 12.8+):** Everything above **plus** native **NVFP4 MoE experts** (`--nvfp4-experts`, `CUDA_R_4F_E2M1` + `VEC16_UE4M3`, 2D `16×16` weight scaling + `FP8 E5M2` `dW`).

---

## Installation

**Requirements:** Rust toolchain (`cargo` / `rustc`) and NVIDIA CUDA Toolkit (`nvcc`, `cudart`, `cublas`, `cublasLt`; CUDA 12.x+ for `sm_89`/`sm_90`, CUDA 12.8+ / 13.x for `sm_120` Blackwell). On Windows, MSVC Build Tools (`cl.exe`, `lib.exe`) are also required.

### Linux / WSL
```bash
git clone https://github.com/raspy135/Yunagi.git && cd Yunagi
./install.sh                  # builds multi-arch sm_80..sm_120 fatbin -> ~/.local/bin/yunagi
# Faster single-GPU native build:
./install.sh --native         # auto-detects local GPU compute capability via nvidia-smi
# Or explicit arch:
./install.sh --arch sm_89     # e.g. RTX 4090
```

### Windows (PowerShell)
```powershell
git clone https://github.com/raspy135/Yunagi.git; cd Yunagi
.\install.ps1                 # builds multi-arch fatbin -> %USERPROFILE%\.local\bin\yunagi.exe
# Faster single-GPU native build:
.\install.ps1 -Native
# Or explicit arch:
.\install.ps1 -Arch sm_120
```

### Manual Cargo Build
```bash
cd rust-engine
PT_CUDA_ARCH=sm_120 cargo build --release --bin yunagi
```

---

## Usage

### 1. Verify CUDA Kernels (`9/9` Self-Tests)
```bash
yunagi --self-test
```

### 2. Synthetic Throughput & Live VRAM Check (No Dataset Required)
```bash
# 135M Dense FP8 (SOTA v4)
yunagi --preset 135m --fp8-gemm --sota --synth --steps 5

# 10.2B-A1.15B Coarse ReLU^2 MoE with Blackwell NVFP4 Experts (fits 24-32 GB GPU)
yunagi --preset moe-10b-coarse --nvfp4-experts --grad-ckpt --dion-div 4 --synth --steps 4

# 3.6B-A423M ReLU^2 MoE with NVFP4 Experts (RTX 5090 / PRO 6000 --auto-vram)
yunagi --preset moe-4b --nvfp4-experts --auto-vram --dion-div 4 --synth --steps 4
```

### 3. Train on Tokenized `uint16` Binary Shards
Prepare FineWeb-Edu shards (optional Python helper in [scripts/prep_fineweb.py](scripts/prep_fineweb.py)) or supply any flat little-endian `uint16` token file (`vocab=32768`):
```bash
yunagi --preset 135m --fp8-gemm --sota \
  --steps 1221 --train data/fw_train_1b.bin --val data/fw_val_4m.bin \
  --log logs/run.jsonl
```

### Key CLI Flags
| Flag | Description |
|---|---|
| `--preset <name>` | `135m`, `1b`, `2b`, `moe-518m`, `moe-4b`, `moe-10b`, `moe-10b-coarse`, `moe-15b`, `moe-15b-coarse`, `moe-20b`, `moe-40b` |
| `--sota` | SOTA v4 recipe (Polar Express + MuonEq + NorMuon + Cautious WD + WSD + `v_gate` + `o_gate` + U-Net + `smear_gate` + `ReLU²` + `γ=0.75`) |
| `--fp8-gemm` / `--no-fp8-gemm` | Dynamic FP8 `E4M3` fwd / paired `E5M2` bwd GEMMs (`sm_89+`; auto-disables cleanly on `sm_80/86`) |
| `--fp8-experts` / `--no-fp8-experts` | Native `2.02 B/p` FP8-SR MoE experts (`sm_89+` required) |
| `--nvfp4-experts` / `--cache-fp4-wt` | Blackwell `sm_100+/120` NVFP4 (`E2M1` + `VEC16_UE4M3`) MoE experts (keeps `2.02 B/p` FP8-SR master weights; optional `+1.125 B/p` cached `W_fp4`+`W_fp4^T`) |
| `--dion-div <k>` | Expert-only Dion orthogonalization divisor (e.g., `2` or `4` for faster large-MoE optimizer steps) |
| `--grad-ckpt` / `--no-grad-ckpt` / `--ckpt-layers <K>` | Full, disabled, or selective first-`K` layer activation checkpointing |
| `--cache-fp8-wt` / `--auto-vram` | Cache transposed `W_fp8^T` (or `W_fp4`+`W_fp4^T`) or auto-tune checkpointing + caching to available VRAM |
| `--mb <n>` / `--grad-accum <n>` | Microbatch size and gradient accumulation steps |
| `--muon-lr-scale <f>` / `--muon-wd <f>` / `--init-gamma <f>` / `--bias-gamma <f>` | Optimizer LR/WD, matrix-only `γ`-init, and MoE router bias balance overrides |
| `--relu2` / `--no-relu2` / `--no-ogate` / `--no-unet` | Architecture and ablation switches (`--relu2` works for both dense and MoE experts) |

---

## Acknowledgments & Credits

Yunagi stands directly on open research and code from the community — with special respect and gratitude to:

- **[`karpathy/nanochat`](https://github.com/karpathy/nanochat)** (Andrej Karpathy and contributors): Many of Yunagi's optimizer and architectural gains (Polar Express orthogonalization, MuonEq row equilibration, NorMuon factored variance, Cautious weight decay, `smear_gate`, `resid`/`x0`/`backout` lambdas, `ReLU²` MLP, logit softcap, WSD + momentum schedule, and FP8 `E5M2` backward scaling) were studied from and adapted from `nanochat`.
- **[`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)** (Keller Jordan et al.): Muon optimizer, symmetric U-Net skip connections, and ResFormer value residuals.
- **DeepSeek-V3**: Aux-loss-free MoE router bias load balancing.
- **NVIDIA NVFP4 Pretraining**: 2D `16×16` weight scaling, 1D block-16 `UE4M3` micro-scaling, and stochastic gradient rounding design for Blackwell `sm_120` experts.
- **Gated Attention** (NeurIPS 2025) & **FlashAttention-2** (Tri Dao): Per-head attention output gating and tiled online-softmax attention.

---

## Repository Layout

- `rust-engine/` — Standalone Rust + CUDA engine (`src/muon_main.rs`, `src/muon_ffi.rs`, `kernels/muon_cuda.cu`, `build.rs`)
- `install.sh` / `install.ps1` — Linux/WSL and Windows installers
- `docs/showcase.html` — Interactive offline benchmark & VRAM report
- `logs/` — Verified `.jsonl` benchmark logs referenced in this README
- `scripts/prep_fineweb.py` — Optional FineWeb-Edu `uint16` tokenizer helper

## License

MIT — see [LICENSE](LICENSE).
