# Yunagi

**An experimental, memory-efficient LLM pretraining engine for consumer GPUs.**

Yunagi is a standalone **Rust + CUDA (`sm_80`–`sm_120`)** pretraining engine with zero Python/PyTorch runtime dependencies and zero `torch.compile` startup overhead. It is built around **Zero-`G` blockwise `int8` Muon** (`3.02 B/p` dense BF16, `2.02 B/p` native FP8-SR MoE experts), **Blackwell `sm_120` NVFP4 MoE experts** (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`), **Qwen4 / DeepSeek-style Engram conditional memory** (configurable **Host DRAM** or **GPU VRAM**, `4.13 B/p` BF16-SR Row-Adam), unbiased Philox stochastic rounding, PTX `mma.sync` FlashAttention-2, and a zero-byte-overhead Transformer architecture combining techniques adapted from [`karpathy/nanochat`](https://github.com/karpathy/nanochat) and `modded-nanogpt`.

> **Status:** Research / experimental. Core kernels are verified by 18 built-in CUDA self-tests (`yunagi --self-test`), including SFT masked Cross-Entropy, zero-tax full-state `TSK2` resume, and all 5 frontier architecture extensions. 40M-token FineWeb-Edu (dense, DRAM Engram, NVFP4 MoE, frontier ablations), 1.0B–1.2B-token endurance, and 10.2B–19.0B MoE+Engram VRAM benchmarks are hardware-measured below. Large-horizon multi-billion-parameter convergence scaling is still under active investigation.

---

## Benchmarks (Hardware-Measured)

### 1. Matched 40.0M-Token FineWeb-Edu (`135M` active, `T=512`, `32K` batch, single RTX PRO 6000 Blackwell)

![Matched 40.0M-Token FineWeb-Edu Convergence and Peak VRAM](docs/bench_40m_engram.svg)

| Engine | Total Params (2D) | 2D Static B/p | Static / Peak VRAM | Train Tok/s | 40M Val PPL | To `50.54` PPL | To `87.82` PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch Fused AdamW (BF16 ref) | 135M (85M) | 16.00 | 1.54 / 6.75 GiB | 135.6k | 87.82 | — | 295.1s · 40.0M |
| [`karpathy/nanochat`](https://github.com/karpathy/nanochat) `d12` (FP8 + VE) | 286M (85M) | 12.00 | 2.64 / 10.47 GiB | 204.2k* | 50.54 | 195.9s* · 40.0M | 80.3s* · 16.6M |
| **Yunagi SOTA v4 (FP8, zero VE)** | **135M (85M)** | **3.02** | **0.71 / ~1.65 GiB** | **186.4k** | **49.41** | **200.1s · 37.2M** | **79.9s · 14.9M** |
| **Yunagi SOTA v4 + 64M DRAM Engram** | **200M (85M)** | **3.02** | **0.72 / ~1.73 GiB** *(+0.26 GiB DRAM)* | **181.7k** | **48.68** | **197.0s · 35.8M** | **79.5s · 14.8M** |

**Accounting notes:**
- `*nanochat` train times and `204.2k tok/s` exclude its `14.3s` `torch.compile` startup (`190.3k tok/s` wall; `210.2s` wall to `50.54`; `94.6s` wall to `87.82`). Yunagi has zero compile wait (`182.9k` wall incl. 15 evals; `203.7s` wall to `50.54`; `81.4s` wall to `87.82`).
- Running Yunagi with `--no-ogate --no-unet` (SOTA v3) reaches `200.9k tok/s`, `49.91` final PPL, and hits `50.54` in `190.8s` train (`38.3M` tokens).
- `nanochat d12` carries `151M` lookup Value Embedding parameters (`286M` total); Yunagi carries zero Value Embeddings (`135M` total). `40M` tokens (`~0.3 tok/param`) verifies early-to-mid convergence — longer-horizon (`200M+` tokens) scaling against `nanochat`'s Value Embeddings is not yet tested.

### 2. Single-GPU Capacity Without CPU Offloading (SOTA v4 + VRAM Engram)

Live hardware measurement on **`10.21B-A1.15B` MoE** (`24L, D=2048, E=64 top-4 + shared, T=1024`, activation checkpointing): **`20.14 GiB` static / `23.61 GiB` live peak VRAM** (vs `~59 GiB` for 8-bit AdamW and `~154 GiB` for FP32 AdamW). With **SOTA v4 + on-GPU VRAM Engram (`4.13 B/p`)** enabled completely inside VRAM (zero CPU offloading):

| Single GPU | Stock AdamW (`16 B/p`) | 8-bit AdamW (`6 B/p`) | Yunagi SOTA v4 Dense (`3.02 B/p` + VRAM Engram) | Yunagi SOTA v4 FP8-SR MoE (`2.02 B/p` + VRAM Engram, `sm_89+`) |
|---|---|---|---|---|
| **16 GB** (RTX 4060 Ti / 5060 Ti / 5070 Ti / 5080) | ~0.8B | ~2.0B | ~3.0B + 512M Engram *(~3.7B w/ DRAM Engram)* | ~5.5B-A0.6B + 512M Engram *(~6.5B w/ DRAM Engram)* |
| **24 GB** (RTX 4090 · 3090 BF16) | ~1.3B | ~3.3B | ~6.0B + 512M Engram *(~6.6B w/ DRAM Engram)* | ~8.5B-A1B + 1B Engram *(**10.2B-A1.15B** + 2B DRAM Engram, 4090+)* |
| **32 GB** (RTX 5090) | ~1.8B | ~4.6B | ~8.0B + 1B Engram *(~9.0B w/ DRAM Engram)* | ~12B-A1.2B + 1B Engram *(**15B-A1.15B** + 4B DRAM Engram)* |
| **96 GB** (RTX PRO 6000) | ~5.5B | ~14B | ~25B + 3B Engram *(~28B w/ DRAM Engram)* | ~38B-A3.5B + 4B Engram *(~42B w/ DRAM Engram)* |

*Note: All default `configs/*.conf` profiles place the Engram table in Host DRAM (`engram_device = dram`, `+0.13 GiB` VRAM, `-2.5%` tok/s) to preserve full backbone VRAM capacity, or you can pass `--engram-device vram` for 100% on-GPU execution shown above.*

### 3. Blackwell NVFP4 MoE Experts (`sm_120`, Experts-Only)

![Blackwell sm_120 NVFP4 Speed and MoE + Host-DRAM Engram Footprint](docs/bench_nvfp4_scale.svg)

On Blackwell (`sm_100` / `sm_120`, CUDA 12.8+), `--nvfp4-experts` runs routed MoE expert forward and `dX` GEMMs on native `CUDA_R_4F_E2M1` Tensor Cores (`128×4` swizzled `VEC16_UE4M3` block-16 scaling, 2D `16×16` weight quantization from `2.02 B/p` FP8-SR master weights, unbiased stochastic rounding on `dY`, and `FP8 E5M2×E4M3` `dW`), while keeping attention, shared FFN, router, embeddings, and `lm_head` in FP8/BF16:

| Benchmark (RTX PRO 6000 Blackwell) | FP8 Experts | **NVFP4 Experts** | Delta |
|---|---:|---:|---:|
| **`moe-518m` (`135M` active) — 40.0M FineWeb-Edu Val PPL** | `51.03` | **`50.67`** | **`−0.36 PPL` better** *(lower at all 15 checkpoints)* |
| **`moe-518m` Live Peak VRAM** | `7.95 GiB` | **`7.55 GiB`** | **`−400 MiB`** *(no `z_in_fp8`/`h_fp8` act buffers)* |
| **`moe-10b-coarse` (`10.2B-A1.15B`, `E=32 k=2 d_exp=3072 ReLU²`) Expert Fwd** | `3.49 ms/L` | **`2.19 ms/L`** | **`1.59×` faster** |
| **`moe-10b-coarse` Full `fwd+bwd` (`32K` tok, `grad-ckpt`, cached)** | `1,535.9 ms` | **`1,433.6 ms`** | **`+7.1%` end-to-end** (`~21.7K` tok/s @ 262K batch) |
| **Raw `cublasLt` GEMM (`M=1024, N=3072, K=2048` / `4096×2048×2048`)** | `314 / 670 TF` | **`570 / 1,046 TF`** | **`1.82×` / `1.56×`** |

*Note: NVFP4 Tensor Cores shine on wider coarse experts (`d_exp >= 2048`); on tiny narrow experts (`moe-518m`, `d_exp=512`), `FP8` and `NVFP4` run at similar speed while NVFP4 still improves PPL via finer block-16 scaling + `E5M2` `dW`.*

### 4. Qwen4 / DeepSeek-Style Engram Conditional Memory (`--engram`, DRAM or VRAM)

`--engram` attaches multi-head hashed bigram + trigram conditional memory (distinct prime buckets, RMSNorm context-aware sigmoid gating, causal dilated depthwise `conv1d`, and `4.13 B/p` lazy sparse Row-wise Adam with BF16 stochastic rounding) to early layer(s) (default `L2`). Placement is configurable via `--engram-device dram|vram`:

- **40.0M FineWeb-Edu (`135M` SOTA + `64M` DRAM Engram, `L2`):** **`48.68` Val PPL** (`−0.73 PPL` vs `49.41` baseline, lower at every checkpoint from `13M` to `40M`), **`181.7k tok/s`** (`−2.5%` overhead), **`+0.01 GiB` static VRAM** (`0.26 GiB` Host DRAM).
- **`15B-A1B` + `4.0B` DRAM Engram (`19.05B` total / `1.16B` active, `moe-15b-coarse --nvfp4-experts`):** **`29.27 GiB` static VRAM** (`+0.04 GiB` over `29.23 GiB` baseline; `0.13 GiB` total Engram VRAM) + **`15.38 GiB` Host DRAM**, with **zero throughput penalty** (`4.9k` vs `4.8k tok/s`).

### 5. Long-Run Stochastic-Rounding Endurance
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
- **Blackwell (`sm_100` / `sm_120` — RTX 5060 Ti 16 GB, 5070 Ti, 5080, 5090, PRO 6000, B200; CUDA 12.8+):** Everything above **plus** native **NVFP4 MoE experts** (`--nvfp4-experts`, `CUDA_R_4F_E2M1` + `VEC16_UE4M3`, 2D `16×16` weight scaling + `FP8 E5M2` `dW`).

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

## End-to-End Training Workflow

```mermaid
flowchart TD
    S1["1. Choose Architecture & Model Size\nPick or edit configs/*.conf (Dense 135M-7B, MoE 518M-40B,\nSOTA v4 + Engram, optional GQA/SWA/AttnRes/Loop/MTP)"]
    S2["2. Prepare Pretraining Data\nFlat little-endian uint16 token shards: train.bin & val.bin\n(vocab = 32768; helper: scripts/prep_fineweb.py)"]
    S3["3. Run Pretraining\nyunagi --config <conf> --train train.bin --val val.bin\n--save-resume run.tsk2 --save-ckpt base.bin"]
    S3R["Pause / Crash Recovery (Optional)\nTouch PAUSE or resume anytime via --resume run.tsk2\n(zero-tax exact step, RNG, optimizer & Engram restore)"]
    S4["4. Prepare SFT Data\nFlat uint16 train.bin + aligned uint8 train.bin.mask\n(1 = assistant target token, 0 = ignored; helper: scripts/prep_sft.py)"]
    S5["5. Run Native SFT\nyunagi --config <conf> --sft --load-init base.bin\n--train sft/train.bin --val sft/val.bin --save-ckpt chat.bin"]
    S6["6. Chat or Export\nInteractive chat: scripts/chat_engram.py\nHuggingFace BF16/FP8 (for Transformers/vLLM/GGUF): scripts/export_hf.py"]

    S1 --> S2 --> S3
    S3 -. "--resume run.tsk2" .-> S3R -.-> S3
    S3 --> S4 --> S5 --> S6
```

**Supported Binary Data Formats** *(zero Python dataloader needed during training)*:

| Stage | Files | Exact Binary Format | Helper Script |
|---|---|---|---|
| **Pretraining** | `train.bin`, `val.bin` | Flat stream of little-endian `uint16` token IDs (`0..vocab-1`, default `vocab=32768`, no header) | [scripts/prep_fineweb.py](scripts/prep_fineweb.py) |
| **SFT (`--sft`)** | `train.bin` + `train.bin.mask` *(auto-loaded)* | `train.bin`: flat little-endian `uint16` tokens; `.mask`: 1:1 aligned `uint8` bytes (`1` = train loss on assistant token, `0` = masked as `ignore_index = -100`) | [scripts/prep_sft.py](scripts/prep_sft.py) |
| **Export (HF / GGUF)** | `base.bin` / `chat.bin` (`TSKI`) or `run.tsk2` (`TSK2`) | Converts Yunagi checkpoints + `.conf` → HuggingFace `safetensors` (`BF16` or `FP8 F8_E4M3`), `config.json`, `modeling_yunagi.py`, and tokenizer | [scripts/export_hf.py](scripts/export_hf.py) |

---

## Usage

### 1. Verify CUDA Kernels (`18/18` Self-Tests)
```bash
yunagi --self-test
```

### 2. Model Profiles (`configs/*.conf`)
All model architectures (dense, MoE, Engram, and frontier extensions) live as plain-text `key = value` files under [`configs/`](configs/). For best Time-to-PPL out of the box, **SOTA v4 + Host-DRAM Engram** (`+0 GiB` static VRAM) is enabled by default across all profiles — pass `--engram-device vram` if you have spare VRAM, or `--no-engram` to disable Engram.

| Dense Profiles | Active + Engram | Static VRAM (+DRAM) | Target GPU | MoE Profiles | Active + MoE + Engram | Static VRAM (+DRAM) | Target GPU |
|---|---|---|---|---|---|---|---|
| `dense-135m.conf` | `135M + 64M` | `~0.72 GiB` *(+0.26G)* | 4–8 GB+ | `moe-518m.conf` | `136M / 518M + 128M` | `~1.9 GiB` *(+0.5G)* | 8 GB+ |
| `dense-135m-engram150m.conf` | `136M + 150M` *(VRAM)* | `~1.9 GiB` | 8–12 GB+ | `moe-1.5b.conf` | `236M / 1.5B + 256M` | `~3.2 GiB` *(+1.1G)* | 8–12 GB |
| `dense-350m.conf` | `336M + 150M` | `~1.2 GiB` *(+0.6G)* | 8 GB+ | `moe-4b.conf` | `423M / 3.6B + 1B` | `~7.3 GiB` *(+4.1G)* | 12–16 GB |
| `dense-500m.conf` | `514M + 256M` | `~1.8 GiB` *(+1.1G)* | 8–12 GB | `moe-7b.conf` | `748M / 7.0B + 2B` | `~14.0 GiB` *(+8.2G)* | 16–24 GB |
| `dense-1b.conf` | `0.97B + 512M` | `~3.3 GiB` *(+2.1G)* | 8–12 GB | `moe-10b.conf` / `-coarse.conf` | `1.15B / 10.2B + 2B` | `~20.3 GiB` *(+8.2G)* | 24–32 GB |
| `dense-2b.conf` | `1.97B + 1B` | `~6.2 GiB` *(+4.1G)* | 12–16 GB | `moe-15b.conf` / `-coarse.conf` | `1.15B / 15.0B + 4B` | `~29.4 GiB` *(+15.4G)* | 32 GB (5090) |
| `dense-4b.conf` | `3.73B + 2B` | `~11.3 GiB` *(+8.2G)* | 16–24 GB | `moe-15b-engram4b.conf` | `1.16B / 15.0B + 4B` | `~29.3 GiB` *(+15.4G)* | 32 GB + 32G RAM |
| `dense-7b.conf` | `6.58B + 2B` | `~19.6 GiB` *(+8.2G)* | 24–32 GB | `moe-20b.conf` / `moe-40b.conf` | `20B` / `40B + 4B` | `~39.6` / `~77.7 GiB` | 48–96 GB |
| `dense-135m-frontier.conf` | `135M` *(18 eff L + MTP + 64M)* | `~0.74 GiB` *(+0.26G)* | 8 GB | `moe-4b-frontier.conf` | `384M / 3.5B` *(30 eff L + 1B)* | `~7.1 GiB` *(+4.1G)* | 12–16 GB+ |
| `dense-1b-frontier.conf` | `0.91B` *(GQA+SWA+AttnRes+MTP+512M)* | `~3.0 GiB` *(+2.1G)* | 8–12 GB+ | *(All 5 frontier extensions configurable in any `.conf`)* | — | — | — |

### 3. Synthetic Throughput & Live VRAM Check (No Dataset Required)
```bash
# 350M Dense SOTA v4 + 150M DRAM Engram
yunagi --config configs/dense-350m.conf --synth --steps 5

# 10.2B-A1.15B Coarse ReLU^2 MoE + 2B DRAM Engram with Blackwell NVFP4 Experts (fits 24-32 GB GPU)
yunagi --config configs/moe-10b-coarse.conf --nvfp4-experts --synth --steps 4

# 15B-A1B + 4B Host-DRAM Engram (19.05B total, ~29.3 GiB static VRAM + 15.4 GiB Host DRAM)
yunagi --config configs/moe-15b-coarse.conf --nvfp4-experts --synth --steps 4
```

### 4. Pretraining, Zero-Tax Resume, Native SFT & HuggingFace Export
Prepare FineWeb-Edu shards (optional Python helper in [scripts/prep_fineweb.py](scripts/prep_fineweb.py)) or supply any flat little-endian `uint16` token file (`vocab=32768`):
```bash
# Pretrain with SOTA v4 + Engram (defaults in dense-135m.conf) & atomic zero-tax snapshots (TSK2 v2)
yunagi --config configs/dense-135m.conf \
  --steps 18311 --train data/fw_train_1b.bin --val data/fw_val_4m.bin \
  --save-resume checkpoints/run.tsk2 --ckpt-every 2000 --keep-last 3 \
  --save-ckpt checkpoints/base.bin --log logs/run.jsonl

# Resume seamlessly with zero tax (exact step, RNG, optimizer & Engram state)
# Tip: create a 'PAUSE' file in the working directory to snapshot cleanly and exit on demand.
yunagi --config configs/dense-135m.conf \
  --steps 18311 --train data/fw_train_1b.bin --val data/fw_val_4m.bin \
  --resume checkpoints/run.tsk2 --save-resume checkpoints/run.tsk2 \
  --save-ckpt checkpoints/base.bin --log logs/run.jsonl

# Native assistant-only loss-masked SFT (auto-loads train.bin.mask, zero extra VRAM)
yunagi --config configs/dense-135m-engram150m.conf --sft \
  --steps 130 --mb 16 --grad-accum 1 \
  --load-init checkpoints/base.bin --save-ckpt checkpoints/chat.bin \
  --train data/everyday_chat/train.bin --val data/everyday_chat/val.bin

# Export trained checkpoint (TSKI .bin or TSK2 .tsk2) to HuggingFace safetensors (BF16 or FP8)
python scripts/export_hf.py --config configs/dense-135m-engram150m.conf \
  --ckpt checkpoints/chat.bin --out exports/my-yunagi-fp8 --dtype fp8
```

### Frontier Architecture Extensions (`.conf` Keys)
All five modern architecture extensions (inspired by Qwen3.5/4, Inkling-2, DeepSeek-V3, Kimi, and Gemma 3) are optional, default to off/standard, compose cleanly with `grad_ckpt`, `Engram`, `FP8`/`NVFP4` MoE, and zero-tax `TSK2` resume, and are configured solely inside `--config <file>`:

| `.conf` Key(s) | Default | Description |
|---|---|---|
| `kv_sconv = 4` | `0` (off) | Identity-initialized causal depthwise short-conv on `K` & `V` before RoPE (Qwen3.5 / Inkling-2) |
| `kv_heads = <K>` | `0` (MHA) | Grouped-Query Attention (GQA) KV head count (must divide `heads`; shrinks KV cache & speeds up FA2) |
| `swa_window = <W>`, `swa_global_every = <N>` | `0`, `4` | Hybrid Sliding-Window Attention with true FA2 tile-skipping; every `N`-th layer + final layer stays global |
| `attn_res_block = <B>` | `0` (off) | Block Attention Residuals (Kimi / Inkling-2): depth-wise RMSNorm softmax over block states; works with `grad_ckpt` & looping |
| `loop_start`, `loop_end`, `loop_passes` | `0, 0, 1` | Looped Transformer Core: repeats physical layers `[loop_start..loop_end)` `K` times (`0 B/p` extra weight VRAM) |
| `mtp_depth = 1`, `mtp_weight = 0.3` | `0`, `0.3` | DeepSeek-V3 / Qwen4 Multi-Token Prediction (`t+2` auxiliary head, shared `embed`/`lm_head`, discarded at inference) |

**Matched 40.0M-Token FineWeb-Edu A/B Benchmarks** (`135M` SOTA v4 FP8 baseline, `seq_len=512`, RTX PRO 6000, identical data/seed/LR):

| Configuration | Params (Train / Infer) | Static VRAM | Steady tok/s | Val PPL (40M) | Δ PPL vs Base |
|---|---:|---:|---:|---:|---:|
| **Baseline** (`dense-135m` SOTA v4 FP8) | 135.3M / 135.3M | 0.71 GiB | 186.4K | `49.41` | — |
| `+ kv_sconv = 4` | 135.4M / 135.4M | 0.71 GiB | 141.1K | `49.38` | `-0.03` |
| `+ kv_heads = 4, swa_window = 256` (3:1) | 125.9M / 125.9M | **0.68 GiB** | **210.6K (+13%)** | `50.44` | `+1.03` *(3× smaller KV)* |
| `+ attn_res_block = 3` (replaces U-Net + `x0`) | 135.3M / 135.3M | 0.71 GiB | 170.3K | `49.41` | `0.00` *(works w/ `grad_ckpt`)* |
| `+ loop_start=3, loop_end=9, loop_passes=2` (18 eff L) | **135.3M / 135.3M** | **0.71 GiB** | 138.3K | **`48.65`** | **`-0.76`** |
| `+ mtp_depth = 1, mtp_weight = 0.3` | 143.6M / **135.3M** | 0.73 GiB | 154.6K | **`48.73`** | **`-0.68`** |
| **Combined: Looped Core + MTP** (`dense-135m-frontier.conf`) | 143.6M / **135.3M** | **0.73 GiB** | 118.4K | **`48.27`** | **`-1.14`** |

### Key CLI Flags
*(Model architecture & frontier keys — `d`, `layers`, `heads`, `kv_heads`, `hd`, `d_ff`, `vocab`, `seq_len`, `n_experts`, `top_k`, `d_exp`, `d_shared`, `tied_embed`, `relu2`, `engram_*`, `kv_sconv`, `swa_*`, `attn_res_block`, `loop_*`, `mtp_*` — are configured cleanly inside `--config <file>`.)*

| Flag | Description |
|---|---|
| `--config <file>` | Model profile `.conf` file (required; see `configs/*.conf` or copy to customize) |
| `--sota` | Apply SOTA v4 recipe (Polar Express + MuonEq + NorMuon + Cautious WD + WSD + `v_gate` + `o_gate` + U-Net + `smear_gate` + `ReLU²` + `γ=0.75`) |
| `--sft` | Supervised fine-tuning mode (assistant-only `.mask` loss masking with `ignore_index=-100`, `0.15×` LR, `0` WD) |
| `--fp8-gemm` / `--no-fp8-gemm` | Dynamic FP8 `E4M3` fwd / paired `E5M2` bwd GEMMs (`sm_89+`; auto-disables cleanly on `sm_80/86`) |
| `--fp8-experts` / `--no-fp8-experts` | Native `2.02 B/p` FP8-SR MoE experts (`sm_89+` required) |
| `--nvfp4-experts` / `--cache-fp4-wt` | Blackwell `sm_100+/120` NVFP4 (`E2M1` + `VEC16_UE4M3`) MoE experts (keeps `2.02 B/p` FP8-SR master weights; optional cached `W_fp4`+`W_fp4^T`) |
| `--engram` / `--no-engram` / `--engram-device dram\|vram` | Toggle Qwen4 / DeepSeek-style hashed $n$-gram Engram memory (`4.13 B/p` lazy sparse Row-Adam) and choose Host DRAM or GPU VRAM |
| `--engram-params <N>` / `--engram-lr <F>` | Override Engram table size (e.g. `150m`, `4b`) or sparse table LR |
| `--grad-ckpt` / `--no-grad-ckpt` / `--ckpt-layers <K>` | Full, disabled, or selective first-`K` layer activation checkpointing |
| `--cache-fp8-wt` / `--auto-vram` | Cache transposed `W_fp8^T` (or `W_fp4`+`W_fp4^T`) or auto-tune checkpointing + caching to available VRAM |
| `--mb <n>` / `--grad-accum <n>` / `--steps <n>` | Override microbatch size, gradient accumulation steps, or total optimizer steps |
| `--lr <f>` / `--muon-lr <f>` / `--muon-lr-scale <f>` / `--muon-wd <f>` / `--warmup <n>` | Runtime optimizer and schedule overrides |
| `--save-resume <path>` / `--resume <path>` / `--ckpt-every <n>` / `--keep-last <n>` | Atomic zero-tax full-state `TSK2` snapshots & rolling retention |
| `--load-init <bin>` / `--save-ckpt <bin>` / `--start-step <n>` | Weights-only `TSKI` v1 checkpoints (for SFT / inference / continuation) |

---

## Checkpointing & Zero-Tax Resume

Multi-day pretraining runs need crash-safe snapshots that resume without a loss spike or wasted warmup. Yunagi provides two checkpoint formats:

| Format | Flags | Contents | Use Case |
|---|---|---|---|
| **Full-State Snapshot (`TSK2` v2)** | `--save-resume`, `--resume` | Exact step, LR/data cursor, `adam_step`, Philox `sr_seed`, all weights (BF16 / FP8-SR + scales), `int8` Muon momentum + scales + NorMuon `v`, Adam `m`/`v`, MoE `expert_bias`, and full Engram `w`/`m`/`v`/`step` | Pausing, crash recovery, and multi-day pretraining with **zero resume tax** (`step3_diff = 0.000000` in `--self-test`) |
| **Weights-Only (`TSKI` v1)** | `--save-ckpt`, `--load-init` | Compact BF16/FP8 model + Engram weights only | Inference, SFT (`--sft`), or starting a new LR schedule (`--start-step`) |

### Multi-Day Pretraining & Crash Recovery
```bash
# Start a long run with periodic atomic full-state snapshots (keeps latest 3 step archives)
yunagi --config configs/dense-350m.conf \
  --steps 50000 --train data/fw_train_1b.bin --val data/fw_val_4m.bin \
  --save-resume checkpoints/dense350m.tsk2 --ckpt-every 2000 --keep-last 3 \
  --save-ckpt checkpoints/dense350m_final.bin \
  --log logs/dense350m.jsonl

# Resume after a crash, reboot, or pause — exact step, data position, RNG, and optimizer state
yunagi --config configs/dense-350m.conf \
  --steps 50000 --train data/fw_train_1b.bin --val data/fw_val_4m.bin \
  --resume checkpoints/dense350m.tsk2 \
  --save-resume checkpoints/dense350m.tsk2 --ckpt-every 2000 --keep-last 3 \
  --save-ckpt checkpoints/dense350m_final.bin \
  --log logs/dense350m.jsonl
```

### Safety & Operational Details
- **Crash-safe atomic writes:** Every `TSK2` snapshot writes to `<path>.tmp`, flushes to disk (`sync_all()`), and atomically renames over `<path>` — a power loss mid-write never corrupts your previous snapshot.
- **Rolling retention (`--keep-last <N>`):** Alongside the always-latest `<path>`, periodic saves copy `<path>.step<S>` and prune older archives beyond `N` (default `3`, set `1` to keep only the latest file).
- **Graceful on-demand pause:** Need the GPU back mid-run? Create an empty `PAUSE` file in the working directory (or `<save_resume>.pause`):
  ```bash
  touch PAUSE                  # Linux / WSL
  New-Item PAUSE -ItemType File  # Windows PowerShell
  ```
  Yunagi finishes the current optimizer step, writes a clean atomic `TSK2` snapshot, removes the `PAUSE` trigger file, and exits cleanly.
- **Seamless log continuation:** When `--resume` is active, `--log <jsonl>` appends to the existing log file rather than overwriting it.
- **Cross-device Engram & cache portability:** A `TSK2` snapshot saved with `--engram-device dram` can be resumed directly on `--engram-device vram` (and vice versa), and cached FP8/NVFP4 expert transposes (`--cache-fp8-wt` / `--cache-fp4-wt`) are automatically rebuilt on restore.
- **Weights-only handoff to SFT:** Pair `--save-resume` (for recovery during pretraining) with `--save-ckpt` (for a clean `TSKI` weights file at the end), then pass `--load-init <file> --sft` to fine-tune.

---

## Acknowledgments & Credits

Yunagi stands directly on open research and code from the community — with special respect and gratitude to:

- **[`karpathy/nanochat`](https://github.com/karpathy/nanochat)** (Andrej Karpathy and contributors): Many of Yunagi's optimizer and architectural gains (Polar Express orthogonalization, MuonEq row equilibration, NorMuon factored variance, Cautious weight decay, `smear_gate`, `resid`/`x0`/`backout` lambdas, `ReLU²` MLP, logit softcap, WSD + momentum schedule, and FP8 `E5M2` backward scaling) were studied from and adapted from `nanochat`.
- **[`modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt)** (Keller Jordan et al.): Muon optimizer, symmetric U-Net skip connections, and ResFormer value residuals.
- **DeepSeek-V3 & Engram (`arXiv:2601.07372`) / Qwen3.5 & Qwen4 / Kimi / Inkling-2 / Gemma 3:** Aux-loss-free MoE router bias load balancing, Multi-Token Prediction (MTP), hashed multi-head $n$-gram conditional memory (Engram / PLE), causal KV short-convolution, Block Attention Residuals (AttnRes), Looped Transformer depth reuse, and GQA + Hybrid Sliding-Window Attention.
- **NVIDIA NVFP4 Pretraining**: 2D `16×16` weight scaling, 1D block-16 `UE4M3` micro-scaling, and stochastic gradient rounding design for Blackwell `sm_120` experts.
- **Gated Attention** (NeurIPS 2025) & **FlashAttention-2** (Tri Dao): Per-head attention output gating and tiled online-softmax attention.

---

## Repository Layout

- `configs/` — Ready-to-run dense, MoE, and Engram `.conf` profiles (`135M`–`7B` dense, `518M`–`40B` MoE)
- `rust-engine/` — Standalone Rust + CUDA engine (`src/muon_main.rs`, `src/engram.rs`, `src/muon_ffi.rs`, `kernels/muon_cuda.cu`, `build.rs`)
- `install.sh` / `install.ps1` — Linux/WSL and Windows installers
- `docs/showcase.html` — Interactive offline benchmark & VRAM report
- `logs/` — Verified `.jsonl` benchmark logs referenced in this README
- `scripts/` — Optional helpers (`prep_fineweb.py`, `prep_sft.py`, `chat_engram.py`, `export_hf.py`)

## License

MIT — see [LICENSE](LICENSE).
