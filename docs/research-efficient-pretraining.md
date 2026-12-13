# Research: What's Trending for Efficient LLM Pretraining (2024–2025)

Tailored to `tsuki-pretrain`, whose failed direction was: replacing backprop/AdamW with
hand-crafted "soil" initializations, n-gram PLE features, subsampled analytic Woodbury
second-order updates, and per-block coordinate step scaling.

## TL;DR

The field is NOT trending toward backprop-free or hand-constructed-initialization
pretraining. The measured wins of the last two years come from five orthogonal,
well-validated levers:

1. **Data quality/curation** (largest, most reproducible win)
2. **Optimizers with matrix preconditioning** (Muon-family — real but smaller than claimed)
3. **Low-precision numerics** (BF16 → FP8, and now FP4 research)
4. **Systems/throughput engineering** (MFU: FlashAttention, fused kernels, torch.compile, comm overlap)
5. **Architecture efficiency** (MoE, MTP, QK-norm, weight tying) and smart schedules (WSD decay)

Exotic training-objective replacements (local losses, forward-forward, analytic
second-order updates) have repeatedly failed to scale; the community consensus is that
gradient-based backprop + a good optimizer is not the bottleneck.

---

## 1. Optimizers: Muon is the one real story — but read the fine print

- **Muon** (Newtonian orthogonalization of momentum, Keller et al. 2024) is the
  breakout optimizer. Adopted at scale by **Kimi K2** (1T-param MoE, "clipped Muon",
  reported ~2x token-efficiency class gains over their AdamW baseline) and by the
  **NanoGPT speedrun** (124M model trained in ~3 minutes vs. original ~4 days).
  - Kimi K2 technical report: https://arxiv.org/html/2507.20534
  - Speedrun record history: https://github.com/p-id/nanogpt-speedrun
- **The caveat that matters for this repo**: *"Fantastic Pretraining Optimizers and
  Where to Find Them"* (Wen, Hall, Ma, Liang — Stanford/Marin, 2025) did a rigorous
  fair comparison of 10 optimizers at 0.1B–1.2B scales with proper per-optimizer
  hyperparameter tuning and end-of-training evaluation:
  - Most claimed speedups shrink under fair tuning.
  - Matrix-preconditioner optimizers (Muon, SOAP) still win, but the speedup **decays
    with model scale**: 1.4x at 0.1B → **only ~1.1x at 1.2B**.
  - Comparisons at intermediate checkpoints are misleading; rankings flip during LR decay.
  - Paper: https://arxiv.org/abs/2509.02046
- **Takeaway**: replacing AdamW is worth ~1.1–1.4x, not 2x, and only if you tune the
  optimizer's own hyperparameters. A homemade Woodbury/EMA-Gram second-order scheme
  competing against a *tuned* AdamW at 0.1B is competing at the scale where Muon's
  advantage is *largest* — and Muon/SOAP are the proven occupants of that niche.

## 2. Data: quality filtering and mixture are the biggest lever

- **FineWeb-Edu** (HuggingFace 2024): a small classifier ("is this educational")
  applied to web data gave **better models with ~1/5–1/10 the tokens** vs raw FineWeb.
  This repo already uses FineWeb-Edu — that was the right call.
- **RegMix** (ICLR 2025): learns domain mixture weights as lightweight regression on
  small proxy models instead of grid search. https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html
- **Scaling-law-driven data blending** (Olmix / temperature-scaling of DoReMi/OPT-Max
  style methods): automated mixture tools for Megatron-LM.
  https://github.com/BirgerMoell/olmix
- **Synthetic data**: systematic study of scaling laws/benefits/pitfalls (EMNLP 2025)
  — synthetic data helps when grounded in real corpora and mixed, not as a full
  replacement. https://aclanthology.org/2025.emnlp-main.544
- **Curriculum ordering**: *"How Learning Rate Decay Wastes Your Best Data in
  Curriculum-Based LLM Pretraining"* (Nov 2025): ascending-quality curricula beat
  random shuffling only with constant LR; under standard LR decay the advantage
  vanishes. Fix: moderate decay + checkpoint/model averaging → +1.64% avg benchmark
  score at 1.5B/30B tokens. https://arxiv.org/abs/2511.18903
- **Takeaway**: at a 39M-token/0.1B budget, data quality/mixture and dedup move loss
  far more than any optimizer cleverness.

## 3. Precision & throughput: the boring wins are the big wins

- **FP8 pretraining** went mainstream with **DeepSeek-V3** (fine-grained FP8 weights/
  activations/gradients, ~2x memory+throughput vs BF16). Kimi K2 and GPT-OSS followed.
- The **NanoGPT speedrun** distilled the state of the art in per-GPU throughput:
  FlexAttention, value-padding, FP8 matmuls, optimized initialization, Muon+AdamW
  split (Muon for 2D hidden matrices, AdamW for embeddings/head), distributed
  optimizers. https://github.com/p-id/nanogpt-speedrun
- FP4/microscaling formats are the active research frontier (MX formats survey:
  https://dl.acm.org/doi/10.1145/3848510), but require care (delayed scaling,
  stochastic rounding).
- **Takeaway**: this repo's Rust/CUDA engine work aligns with the trend only if it
  targets MFU (fused kernels, FP8 GEMMs), not if it targets the update rule.

## 4. Architecture efficiency

- **MoE** (DeepSeek-V3: 671B total / 37B active) and **Multi-Token Prediction**
  (DeepSeek-V3 auxiliary MTP head, also boosts inference with speculative decoding).
- QK-Norm, untied low-rank heads, sandwitch/RoPE placement — small but free wins.
- **Overtraining beyond Chinchilla** for inference-optimal serving: small models
  trained on 10–100x Chinchilla-optimal tokens remain loss-log-linear; no plateau
  observed. ICLR 2025: https://proceedings.iclr.cc/paper_files/paper/2025/hash/a91869936a63d814971b6423990ecf6e-Abstract-Conference.html
  and "Beyond Chinchilla-Optimal: Accounting for Inference" https://ar5iv.labs.arxiv.org/html/2401.00448v3

## 5. Schedules & training dynamics

- **WSD schedule** (Warmup-Stable-Decay, MiniCPM) and **1-cycle/cosine re-evaluation**:
  stable-phase training + short decay gives checkpoint-averaging benefits and lets you
  re-decay anytime.
- **Checkpoint/model averaging** as a cheap loss drop at end of training (also the key
  enabler for curriculum learning per §2).
- **Hyperparameter transfer**: LR and weight decay scale predictably with model width
  (muP-style), enabling cheap tuning at small scale that transfers up — this is how
  Muon was made practical for Kimi K2.

## 6. Why the tsuki direction failed (literature-grounded diagnosis)

1. **Backprop is not the bottleneck.** Zero-backprop/local-loss/analytic-VJP methods
   (incl. "forward-forward" style line of work) have never matched end-to-end gradient
   training on LM loss at any scale; the credit-assignment asymmetry from a single
   output-layer softmax + subsampled attention VJP discards most of the signal the
   full backward pass provides.
2. **Hand-crafted "soil" initializations compete against a moving target.** The
   speedrun community showed that *optimized* initialization (muP-scaled, with
   residual/attention scaling) buys a few percent at small scale — but it's folded
   into the baseline everyone uses. N-gram PLE features similarly only help when the
   baseline is weak; a properly-initialized model learns n-grams within ~100M tokens
   anyway.
3. **Second-order-per-layer Woodbury updates** are effectively a crippled, per-layer
   Shampoo/SOAP. SOAP (stochastic Shampoo with eigenbasis caching) already occupies
   that niche, is tuned, and still only ties Muon (1.1x at 1.2B). The EMA-Gram
   approximation drops the crucial eigenbasis refresh.
4. **The evaluation was right though**: fixed 39.3M-token budget vs M0_random_adamw
   is the correct experimental design. The conclusion to draw is not "engineer
   harder" but "switch levers."

## 7. Recommended plan for this repo

Ranked by expected tokens-to-quality win per engineering hour:

1. **Baseline hardening (do first)**: tuned AdamW + cosine/WSD + muP-style init +
   proper LR/WD sweep at 0.1B — this alone typically recovers 10–20% loss vs a
   default-config baseline, and is the fair reference point.
2. **Adopt Muon** (with AdamW for embeddings/lm_head, scaled updates as in Kimi K2
   / speedrun). Expected ~1.1–1.4x token efficiency at your scale, well-tested open
   implementations exist.
3. **FP8 + kernel fusion in the Rust engine**: target >45% MFU. This is where a
   custom engine can genuinely beat stock PyTorch.
4. **Data mixture experiments**: RegMix-style small-proxy regression to tune the
   FineWeb-Edu / SmolTalk / code / wiki blend; consider upweighting high-quality
   late in training (curriculum + moderate decay + checkpoint averaging).
5. **Small architecture wins**: QK-norm, untied low-rank lm_head, sequence-length
   curriculum (short→long).
6. **Only if ambitious**: MTP auxiliary head (cheap, helps both training signal
   density and later speculative decoding).

Abandon: zero-backprop VJPs, per-layer Woodbury solves, handcrafted role embeddings /
induction-head soils. The evidence says those directions are dead ends at every scale
tested publicly.

## 8. Addendum — the goal was memory, not token efficiency

The Tsuki method (no optimizer states, no autograd activation graph, per-layer Woodbury
solves) was chosen primarily to cut VRAM. Re-evaluated under that goal, the research
verdict changes: memory reduction is an active, trending topic, but the wins come from
quantizing/shrinking the standard training loop — not from replacing backprop.

### What's trending for memory-efficient pretraining

1. **Quantized optimizer states (bitsandbytes)** — blockwise 8-bit AdamW/Adafactor
   with dynamic scaling; near-lossless, drop-in, ~4x smaller optimizer states.
   https://rocm.blogs.amd.com/artificial-intelligence/bnb-8bit/README.html
   https://pypi.org/project/adafactor8bit/
2. **8-bit Muon** — *"Effective Quantization of Muon Optimizer States"* (Sep 2025):
   blockwise 8-bit quantization of Muon momentum reaches parity with full-precision
   Muon up to 2.7B params with **62% optimizer-state reduction**. Crucially, Muon's
   orthogonalized updates are *uniquely robust* to linear quantization (no dynamic
   scaling needed, unlike quantized AdamW). This is the single most relevant paper for
   this repo's goal. https://arxiv.org/abs/2509.23106
3. **Low-rank / projection optimizers** — GaLore (NeurIPS 2024) projects gradients
   into a periodically-refreshed low-rank subspace, so optimizer states live in an
   r-dimensional space (r << d); enables pretraining a 7B model on a single 24GB GPU.
   SLTrain, LOMO (merge optimizer states into weights) follow the same theme.
   https://proceedings.neurips.cc/paper_files/paper/2024/file/d63cf0622eed012a17fe88fced64dcb8-Paper-Conference.pdf
4. **Factorized states** — Adafactor (factored second moment) is the old classic;
   adafactor8bit combines both. Muon itself needs only momentum (no second moment),
   so it is *inherently* ~2x lighter than AdamW before any quantization.
5. **Activation memory** — selective activation checkpointing / recomputation
   (NVIDIA NeMo, MSCH, PowerTrain-style per-layer policies), FlashAttention (O(sqrt T)
   activation memory), and microbatching. This is usually the *dominant* VRAM term at
   small batch, not optimizer state.
   https://docs.nvidia.com/nemo-framework/user-guide/24.07/nemotoolkit/features/optimizations/activation_recomputation.html
   https://ieeexplore.ieee.org/document/10670415
6. **Sharding/offload** — ZeRO-style partitioning and CPU/NVMe optimizer offload
   (DeepSpeed, FSDP) trade communication for memory; standard for multi-GPU.
7. **Low-precision training** (FP8, MX-FP4) shrinks weights/grads/activations, with a
   documented token-efficiency tax (e.g. MXFP4 needing ~36% more tokens in an 8B run).
   https://github.com/h9-tec/LLM-Training-Handbook
8. **Survey of the whole space**: *"Navigating LLM Valley: From AdamW to
   Memory-Efficient and Matrix-Based Optimizers"* organizes memory-efficient variants,
   low-rank/projection methods, and matrix optimizers, and explicitly argues for
   jointly evaluating convergence, memory, and implementation complexity.
   https://arxiv.org/abs/2605.09176

### Why the Tsuki approach still fails on its own terms

- The memory it saved (optimizer states + autograd graph) is now achievable *inside*
  the standard paradigm: 8-bit Muon momentum + selective checkpointing gets close to
  the same footprint **without giving up exact gradients** — and exact gradients were
  the thing that made AdamW/Muon baselines win on loss.
- Its substitute credit assignment (single output softmax, subsampled attention VJP,
  EMA-Gram Woodbury) is precisely the part the literature shows cannot match
  end-to-end backprop. Saving memory by degrading the gradient signal loses more in
  token efficiency than it saves in bytes — i.e. it trades the wrong resource.

### Revised recommendation under the memory goal

Ranked by quality-per-VRAM, all compatible with the Rust/CUDA engine:

1. **Muon + 8-bit momentum states** (quantize the momentum buffer blockwise; Muon
   tolerates linear quantization) — this is essentially "Tsuki's memory goal, done
   with exact gradients." Expected: ~2x smaller states than AdamW, ~4x vs FP32 AdamW,
   plus Muon's 1.1–1.4x token efficiency.
2. **Selective activation checkpointing + FlashAttention-style kernels** — attack the
   activation term, which dominates at SEQ_LEN 512/BATCH 16-class runs.
3. **GaLore-style low-rank state projection** if going to 1B+ on one GPU.
4. **FP8 GEMMs** (already in the engine via cublasLt) for weights/grads/activations.
5. Keep AdamW (or 8-bit AdamW) for embedding/lm_head rows as in Kimi K2/speedrun.

## 9. Optimizing both at once: memory AND token efficiency

The two goals are not in conflict — the same modern stack is Pareto-dominant on both axes
over both AdamW and the Tsuki method. Concretely, per component:

| Component | Memory effect | Token-efficiency effect |
|---|---|---|
| Muon (2D matrices) + AdamW (embeddings/head) | ~2x fewer state bytes than AdamW (momentum only, no second moment) | 1.1–1.4x faster convergence (fair-tuned) |
| 8-bit blockwise momentum quantization | another ~62% off Muon states, parity at 2.7B | neutral (Muon is uniquely quantization-robust) |
| Selective activation checkpointing | cuts the dominant VRAM term (activations) at small batch | small recompute cost (~10–30% step time), often offset by larger batch fitting |
| FlashAttention / fused kernels | O(sqrt T) activation memory | major wall-clock (MFU) win |
| FP8 GEMMs (cublasLt — already in this repo's engine) | weights/grads/activations 2x smaller | ~2x matmul throughput |
| Better data (FineWeb-Edu filtering, RegMix mixture) | zero extra memory | biggest single loss-per-token win |
| WSD + checkpoint averaging | near-zero (EMA of last few checkpoints only) | free final-loss drop; enables curriculum |

**Combined target recipe for this repo** (fits the existing Rust/CUDA engine):
1. Backprop + Muon for W_Q/W_K/W_V/W_O/W1/W2/W3, AdamW (8-bit) for embeddings + lm_head.
2. Blockwise-8-bit Muon momentum (linear quantization, per-block scales).
3. FP8 GEMMs; FlashAttention-style attention kernel; selective checkpointing on
   attention/FFN blocks (recompute norms/residuals, keep lm_head logits uncheckpointed).
4. FineWeb-Edu mixture tuned via small-proxy regression; short→long sequence curriculum;
   WSD schedule with final checkpoint averaging.
5. Track two metrics per run in the Astra JSONL logger: `val_loss @ tokens` **and**
   peak `vram_bytes` — plot the Pareto frontier vs the M0/M1 baselines.

Expected outcome vs the M8 Tsuki run: lower VRAM than the AdamW baseline, and
loss beating M1_ryan_ple_adamw (94.79) at the same 39.3M-token budget.

## Key links

- Fair optimizer comparison: https://arxiv.org/abs/2509.02046
- Kimi K2 (clipped Muon at 1T scale): https://arxiv.org/html/2507.20534
- NanoGPT speedrun: https://github.com/p-id/nanogpt-speedrun
- Curriculum + LR decay interplay: https://arxiv.org/abs/2511.18903
- RegMix data mixture regression: https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html
- Synthetic data scaling study: https://aclanthology.org/2025.emnlp-main.544
- Overtraining/beyond-Chinchilla: https://proceedings.iclr.cc/paper_files/paper/2025/hash/a91869936a63d814971b6423990ecf6e-Abstract-Conference.html
- Low-precision survey (MX/FP4): https://dl.acm.org/doi/10.1145/3848510
