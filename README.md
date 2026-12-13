# Tsuki-Muon: Single-GPU Ultra-Low-VRAM LLM Pretraining Engine

Pure **Rust + Blackwell CUDA (`sm_120`)** and **Python/Triton** pretraining engine built around **Zero-`G` Quantized Muon (`3.02 B/p` BF16 / `2.02 B/p` Native FP8-SR MoE Experts)**, single-pass Chunked Linear-CE, QK-Norm, and ResFormer Value Residuals.

## Proven Results (FineWeb-Edu, `40.0M` tokens, `1,221` steps, `135M` active params)

| Engine / Model | Static Footprint (2D / Experts) | VRAM Eff vs 8-bit AdamW (`6 B/p`) | VRAM Eff vs FP32 AdamW (`16 B/p`) | Val PPL (`40M` tok) |
|---|---:|---:|---:|---:|
| PyTorch Fused AdamW Gold (`135M` dense) | `16.00 B/p` | `0.38×` | `1.00×` | `87.82` |
| Python/Triton Stage 2A SR (`135M` dense) | `5.01 B/p` | `1.20×` | `3.19×` | `69.06` |
| Python/Triton `#3A-tuned` Zero-`G` (`135M` dense) | `3.02 B/p` | `1.99×` | `5.31×` | `67.68` |
| Python/Triton Stage 2C BF16 MoE (`518M-A135M`) | `5.01 B/p` | `1.20×` | `3.19×` | `61.10` |
| **Rust/CUDA `tsuki-muon` Native FP8-SR MoE (`518M-A135M`)** | **`2.016 B/p`** | **`2.98×`** | **`7.94×`** | **`62.17`** |

- **`10.21B-A1.15B` Fine-Grained MoE (`24L, D=2048, E=64 top-4 + shared, T=1024`)** verified live in **`20.14 GiB` static (`23.61 GiB` total live GPU VRAM)** — fits on a single 24 GB / 32 GB GPU with zero CPU offloading!
- **`Tsuki-Math-0.15B`** (`152.6M` Deep-Tied `<think>` math reasoner trained from scratch on `1.0B` tokens): `10.56` Val PPL, `9/10` multi-step math suite, `12.0%` zero-shot greedy exact-match on official held-out GSM8K.

## Quick Start

### Pure Rust / Blackwell CUDA Engine (`rust-engine/`)
```powershell
cd rust-engine
cargo build --release --bin tsuki-muon
.\target\release\tsuki-muon.exe --self-test
.\target\release\tsuki-muon.exe --preset moe-518m --fp8-gemm --fp8-experts --steps 1221 --train ..\data\fw_train_1b.bin --val ..\data\fw_val_4m.bin
.\target\release\tsuki-muon.exe --preset moe-10b --fp8-gemm --fp8-experts --grad-ckpt --synth --steps 4
```

### Python / Triton Reference & `Tsuki-Math-0.15B` CLI (`experiments/`)
```bash
PYTHONPATH=experiments python -m unittest -v experiments/test_compact_muon.py
python experiments/chat_math_015b.py
```
