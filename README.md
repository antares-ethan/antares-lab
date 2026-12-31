<div align="center">

# Antares Lab

**Open-Source Model Optimization Research Lab for Multimodal LLMs, RL Post-Training & End-to-End Generative Recommendation Agents**

*Three unified research pillars & verified PyTorch implementations — authored by [Ethan Pu (`antares-ethan`)](https://github.com/antares-ethan)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B%20%7C%20CUDA%20%7C%20MPS%20%7C%20CPU-EE4C2C.svg)](pyproject.toml)
[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest-22C55E.svg)](.github/workflows/ci.yml)

**English** | [简体中文](README.zh-CN.md)

</div>

---

## Overview

**Antares Lab (`v0.7`)** is a structured, hardware-portable research codebase exploring AI-driven HW/SW kernel co-design, multimodal inference efficiency, self-speculative decoding, test-time compute scaling, RL post-training, and million-scale agentic generative recommendation across interconnected tracks:

| Track | Module | Status | Research Focus & Verified Highlights |
| :--- | :--- | :---: | :--- |
| **Core** | `antares_lab.core` | Verified | `CUDA → MPS → CPU` device resolver, deterministic seeding, synchronized wall-clock & accelerator memory profiler, JSON/Markdown reporters |
| **Track 4 · HW/SW Kernel Co-Design** | `antares_lab.kernels` | **v0.7 NEW** | **Fused Online-Softmax & Zero-Materialization `Sink-KIVI` Kernels × Triton Synthesizer × Differential Gate × Arbor UCB1 Search**: **`128.0×`** peak decode scratchpad cut (`16,384 → 128 KB`, `85.3×` w/ `DivMerge`), worst error **`1.49e-07`**, **`29/29`** equivalence PASS & **`4/4` (100%)** adversarial/reward-hacking rejection, **`28.45×` (H100 4-bit)** / **`30.76×` (H100 2-bit)** / **`15.20×` (B200 2-bit)** 16K Arbor roofline (`6.99×–10.63×` HBM cut, `11/11` masked `tl.load`) + [Architecture Blueprint RFC](docs/architecture/hw-sw-kernel-codesign.md) |
| **Track 1 · Dynamic Progressive VLM** | `antares_lab.generative.vision_token_pruning` | **v0.6** | **Multi-Image Dynamic Slice Budgeting × Cross-Layer Progressive Pruning (`Hybrid Dynamic + Pyramid`)**: Qwen2.5-VL native tiling + 4D entropy water-filling (**`+35.9 pp` FG recall**, **`100%` recall at 50%**, **`9.4×` lower L2 vs Attn**), **`1.48×–1.83×`** real wall-clock TTFT speedup (`-53%` to `-74%` KV, **`90.3%`** FG recall vs `1.7%` FastV collapse), **`6.16×–7.54×` (4-bit)** / **`11.18×` (2-bit)** `Progressive × Sink-KIVI` KV compression (`0.9987` cos) + [Architecture Blueprint RFC](docs/architecture/dynamic-progressive-vlm-pruning.md) |
| **Track 1 × 2 · SpecTTS & Loop** | `antares_lab.generative.speculative` + `antares_lab.decision.test_time_scaling` | **v0.5** | **Zero-Aux-Model Layer-Skip Self-Speculative Decoding × Neural PRM Test-Time Scaling** (**`1.93×`** wall-clock decode speedup, **100% greedy exact**, analytical L1 `1.14e-07`, **PRM `45.3% → 85.8%`**, **`+12.6 pp`** equal-latency) + **GLM-5.4 Loop Transformer 48h Study** (**`1.48×`** Post-Loop-1 exit speedup, `-26.3%` 1M MLA KV) + [SpecTTS RFC](docs/architecture/self-speculative-tts.md) · [GLM-5.4 Report](docs/architecture/glm54-loop-transformer-48h-report.md) |
| **Track 3 · Unified Rec-Agent** | `antares_lab.rec_agent` | **v0.4** | **Million-Scale Generative Rec-Agent**: **1M-SID CSR/Bitset Prefix-Trie** (`25.69 MiB`, `26.94 B/item`, **49.6× smaller** than pointer Trie, `5.61 ms` 50K OOS toggle) + **Long-History `rec_agent × Sink-KIVI`** (**5.90× decode speedup**, **3.08×–4.95× KV compression**, **6.7× lower 2-bit L2 error**) + **ETEGRec** alternating joint alignment + **RQ-VAE + GRPO** (**+75% NDCG@10, 100% compliance, 81% cold-start recall**) + [Architecture Blueprint RFC](docs/architecture/generative-rec-agent.md) |
| **Track 1 · Sparse Attention** | `antares_lab.generative.sparse_attention` | **v0.3** | **Three-Branch Native Sparse Attention (`NSA`)** (overlapping compressed coarse + GQA-shared selected fine blocks + chunked sliding window + sigmoid gate fusion) & **`NSA × Sink-KIVI`** co-design (**3.92× decode speedup at S=4096, 94.4% NIAH recall, 18.21× effective decode KV bandwidth reduction**) + [Architecture Blueprint RFC](docs/architecture/native-sparse-attention.md) |
| **Track 1 · KV Compression** | `antares_lab.generative.kv_quant` | **v0.2** | **`Sink-KIVI`** asymmetric 2/4/8-bit bit-packed KV-cache quantization (per-channel Key + per-token Value + FP16 sink/recent protection) & **`DivMerge × Sink-KIVI`** co-design (**12.56× KV at 0.9991 cos**, up to **20.21× KV**) |
| **Track 2 · Decision & RL** | `antares_lab.decision` | **v0.1–v0.6** | Typed `TrajectoryBatch` / `PolicyOptimizer` contracts, critic-free **`GRPOOptimizer`** (group-relative advantages, Dr. GRPO, Schulman-$k_3$ KL, DAPO Clip-Higher), and **`ProcessRewardScorer`** PRM test-time verifier |

Everything runs out-of-the-box on **local PyTorch backends (`MPS` / `CPU`)** and scales directly to **NVIDIA CUDA (`A100` / `H100` / `B200`)** via declarative YAML configs & `benchmarks/cloud_gpu/` recipes.

---

## 1. AI-Driven HW/SW Kernel Co-Design & Automated Synthesis (`antares_lab.kernels`) — v0.7

> Full closed-loop kernel synthesis IR, FlashAttention-2 recomputation backward, algebraic per-channel Key Dot-FMA fusion, Triton AST/SRAM linter, anti-reward-hacking differential gate, Arbor UCB1 search & H100/B200 recipe: **[Architecture Blueprint RFC (English)](docs/architecture/hw-sw-kernel-codesign.md)** | **[架构蓝图 RFC (简体中文)](docs/architecture/hw-sw-kernel-codesign.zh-CN.md)**

Executing quantized `Sink-KIVI` decoding via unfused `cache.materialize() + SDPA` wastes `6.99×–10.63×` HBM traffic and explodes transient scratchpad memory (`16,384 KB` at `S = 4096`), while unconstrained LLM kernel generation suffers from unmasked OOB loads, host sync leaks, SRAM overflows, and silent reward hacking. `antares_lab.kernels` (`v0.7`) delivers a hardware-portable closed-loop stack:

1. **Zero-Materialization Tiled `Sink-KIVI` & Online-Softmax Kernels (`fused_sink_kivi.py`)**: Streams FP16 sinks, bit-packed 2/4/8-bit middle tiles, and FP16 recent tokens with **0 `materialize()` calls** (`128.0×` lower peak scratchpad at `S = 4096, BN = 32`), algebraic per-channel Key Dot-FMA fusion (`q · (c*s + z) = (q*s) · c + (q · z)`), native `DivMerge` `log(token_weights)` bias, Split-KV LSE reduction, and exact recomputation backward (`dQ/dK/dV`).
2. **Schedule-Specialized Triton Synthesizer & Dual Verification Gate (`triton_codegen.py` + `verifier.py`)**: Emits compilable ~236-line dual `@triton.jit` decode + Split-KV reduction kernels (**`11/11` masked `tl.load`, `0` unmasked**), enforced by a deterministic AST/SRAM safety linter and a 29-case multi-regime differential numerical verifier (non-power-of-two lengths, `±12` logit spikes, `scale == 0` groups, gradients, and *Integer Alibi* Top-1 argmax parity).
3. **Verifier-Gated Arbor UCB1 Optimization-Tree Search (`specs.py` + `verifier.py`)**: Explores `FusedAttentionSchedule` mutations over `A100` / `H100` / `B200` profiles with **hard `0.0` reward** on any lint or numerical failure.

<p align="center">
  <img src="docs/kernel_codesign_frontier.png" alt="Antares Lab v0.7 AI-Driven HW/SW Co-Design: Zero-Materialization Scratchpad, H100/B200 Roofline Scaling, Arbor UCB1 Search, and Differential Equivalence Gate" width="100%" />
</p>

### Verified v0.7 HW/SW Co-Design Highlights (`benchmarks/results/kernel_codesign_local.json`)

Reproduce in ~4 s via `antares-lab bench-kernels --config configs/kernel_codesign_local.yaml` (PyTorch `2.15.0`, `MPS Backend`, `float32`, `seed=42`; live CUDA + Triton H100/B200 recipe in `benchmarks/cloud_gpu/run_kernel_codesign_h100.sh`, `$0.35–$0.75/run` on H100):

| Co-Design Dimension | Verified Metric (`v0.7.0` Measured) | Baseline / Comparison |
| :--- | :--- | :--- |
| **Zero-Materialization Scratchpad** (`Suite A`, `S=4096`) | **`128.0×`** scratchpad cut (`16,384 → 128 KB` at `BN=32`); **`85.3×`** with `DivMerge` + `SKV=4` (`192 KB`) | Worst error **`1.49e-07`**, cosine **`1.000000`**, Top-1 argmax **`100.0%`**, `0` `materialize()` calls |
| **Differential Equivalence & Fault Gate** (`Suite B`) | **`29/29 PASS`** across Online SDPA Fwd+Bwd, 8/4/2-bit `Sink-KIVI` Fwd+`dQ`, & accel (fwd `<=9.36e-06`, bwd `<=2.67e-05`, Top-1 **`100%`**) | **`4/4 (100%)`** injected faults rejected (unmasked `tl.load`, `torch.item()`, A100 SRAM overflow, dropped `DivMerge` weights) |
| **Arbor UCB1 Search · `H100 SXM`** (`Suite C`, `S=16384`) | 4-bit **`28.45×`** (`6.99×` HBM, `97.0%` SM eff) · 2-bit **`30.76×`** (**beats Random `29.54×`**, `10.63×` HBM) | All winning schedules emit **`11/11` masked `tl.load`** (`0` unmasked) |
| **Arbor UCB1 Search · `B200 SXM`** (`Suite C`, `S=16384`) | 4-bit **`14.89×`** (`6.99×` HBM, `86.5%` SM eff) · 2-bit **`15.20×`** (**beats Random `13.63×`**, `10.63×` HBM) | Exposes launch-overhead floor (`7.0 μs` vs `~1.0 μs` HBM3e) motivating persistent kernels |

---

## 2. Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Pruning — v0.6

> Full 4D complexity derivation, active-set water-filling & Hamilton rounding invariants, $O(T_{\text{suffix}} \cdot S)$ cross-attention extraction, cumulative `DivMerge` mass conservation & H100 7B-class scaling recipe: **[Architecture Blueprint RFC (English)](docs/architecture/dynamic-progressive-vlm-pruning.md)** | **[架构蓝图 RFC (简体中文)](docs/architecture/dynamic-progressive-vlm-pruning.zh-CN.md)**

Multi-image and high-resolution tiled VLM prompts mix dense OCR/code crops with low-entropy slides and redundant frames. Uniform pruning wastes budget on sparse slices, while single-shot early-layer attention pruning (`FastV`) collapses on heterogeneous scenes (**`1.6%–1.9%`** foreground recall). `antares_lab.generative.vision_token_pruning` (`v0.6`) unifies three training-free mechanisms:

1. **Native-Resolution Tiling & 4D Entropy-Aware Water-Filling (`EntropyDynamicBudgetAllocator`)**: Profiles each slice via bounded-rank von Neumann spectral entropy ($M_{\text{cap}}=128$, `<1 ms`), 2D spatial variation, causal thresholded inter-slice novelty ($\tau=0.65$), and query relevance, then solves exact constrained integer budgets (`waterfill_integer_allocation`, $\sum k_i = K_{\text{total}}$). At `35%` global keep, `Dense Code` keeps **`100%`** and `Dense Doc` keeps **`57%`** while `Sparse Slide` drops to **`14%`** and `Dup Frame` drops to **`5%`**.
2. **Cross-Layer Progressive Prefill (`ProgressiveVLMPrefillStack` + `Hybrid Dynamic + Pyramid`)**: Trims redundant slices pre-layer-0, then executes mid-layer progressive reductions up to the Information-Horizon cap ($\eta = 0.75$) using $O(T_{\text{suffix}} \cdot S)$ live text-to-vision attention (zero $S^2$ materialization) and **cumulative `DivMergePruner` mass conservation** (`prior_token_weights` + proportional $+\log m_j$).
3. **Multiplicative `Progressive × Sink-KIVI` Co-Design**: Composes progressive layer-averaged sequence reduction directly with real `uint8` bit-packed `Sink-KIVI` 4-bit/2-bit KV quantization.

<p align="center">
  <img src="docs/dynamic_progressive_vlm_frontier.png" alt="Antares Lab v0.6 Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Pruning Frontier" width="100%" />
</p>

### Verified v0.6 Multi-Image & Progressive Co-Design Highlights (`benchmarks/results/dynamic_progressive_local.json`)

Reproduce in ~18.5 s via `antares-lab bench-vlm-dynamic --config configs/dynamic_progressive_local.yaml` (PyTorch `2.15.0`, `MPS Backend`, `float16`, `seed=42`; 7B-class CUDA recipe in `benchmarks/cloud_gpu/run_dynamic_progressive_h100.sh`):

| Co-Design Dimension | Verified Metric (`v0.6.0` Measured) | Baseline / Comparison |
| :--- | :--- | :--- |
| **Multi-Image Dynamic Budget** (`Suite A`, `1,984` tok) | **`Dynamic + DivMerge`**: **`64.3% / 82.1% / 100.0%`** FG recall at `25%/35%/50%` (**`+31.2 / +35.9 / +34.5 pp`** vs uniform) | `35%` L2 `0.0241` (**`9.4×`** lower than `Dynamic + Attn` `0.2253`); `50%` L2 `0.0003` (**`110×`** lower than uniform) |
| **Per-Slice Water-Filling** (`35%` global budget) | `Dense Code` **`100%`** · `Dense Doc` **`57%`** · `Sparse Slide` **`14%`** · `Dup Frame` **`5%`** | Uniform keeps `35%` everywhere, starving dense slices and wasting 201 tokens on duplicate frames |
| **Cross-Layer Progressive Prefill** (`Suite B`, `16L D=1024`, `268.5M`) | **`Hybrid Dynamic + Pyramid`**: **`1.26× / 1.48× / 1.52× / 1.83×`** wall-clock TTFT (`151.5 → 82.9 ms`), **`-39.8%` to `-73.7%` KV**, **`90.3% / 65.4%`** FG recall (`35%/25%`), suffix cos **`1.00000 / 0.99998`** | `FastV` collapses to `1.6%–1.9%` FG recall (`0.975–0.981` cos); `PyramidDrop Flat` gets `39.0% / 16.5%` |
| **Multiplicative `Progressive × Sink-KIVI`** (`Suite C`) | **`Hybrid 35% + 4-bit`**: **`6.16×`** KV (`127.0 → 20.6 MiB`, **`0.99872`** cos, `90.3%` FG) · **`Hybrid 25% + 4-bit`**: **`7.54×`** (`16.8 MiB`, **`0.99867`** cos) | **`Hybrid 25% + 2-bit`** reaches **`11.18×`** (`11.4 MiB`, `0.96857` cos) |

---

## 3. Layer-Skip Self-Speculative Decoding × PRM Test-Time Scaling (`SpecTTS`) — v0.5

> Full lossless rejection-sampling proof, KV-reuse early-exit rollback invariants, inverted-U throughput law, compute-optimal crossover analysis & Loop-Transformer outlook: **[Architecture Blueprint RFC (English)](docs/architecture/self-speculative-tts.md)** | **[架构蓝图 RFC (简体中文)](docs/architecture/self-speculative-tts.zh-CN.md)**

Test-time compute scaling improves reasoning accuracy dramatically but multiplies autoregressive decoding latency across $N$ trajectories. `SpecTTS` combines two orthogonal engines inside a single-checkpoint PyTorch stack:

1. **Zero-Auxiliary-Model Layer-Skip Self-Speculative Engine (`antares_lab.generative.speculative`)**: Drafts $K$ tokens through the target Transformer's own early layers (`0 .. E-1`), caches early-layer KV tensors + exit hidden states in `SpeculativeKVCache` (independent per-layer lengths with $O(1)$ rollback), and verifies in parallel through **layers `E .. N-1` ONLY**. Vectorized exact rejection sampling with residual $\text{norm}(\max(0, p - q))$ guarantees **analytical L1 error `1.14e-07`**, **MC TV `0.0086`** (`52.3×` drop from `0.4500`), and **100% bit-exact greedy equivalence**.
2. **Multi-Exit KL Self-Distillation (`compute_early_exit_loss`)**: Aligns early exits to detached final-layer logits, lifting `E=2/12` (83.3% skip) held-out acceptance from **`19.0% → 71.8%`** (`4.36 tok/round`, **`2.45×`** layer-step savings, beating non-reusing selective skip `34.6% / 1.47×`).
3. **Neural PRM Test-Time Scaling (`antares_lab.decision.test_time_scaling`)**: Pairs a trainable `ProcessRewardScorer` (`0.3 μs/traj` amortized, `<0.01%` overhead) with 5 step-aggregation modes (`min`/`prod`/`mean`/`last`/`log_mean_exp`), `weighted_majority_vote`, diversity-penalized `prm_beam_select`, and exact-sum water-filling `allocate_compute_optimal_budget`.

<p align="center">
  <img src="docs/spec_tts_frontier.png" alt="Antares Lab v0.5 SpecTTS Co-Design Frontier: Self-Distillation, Wall-Clock Speedup Surface, Neural PRM Test-Time Scaling, and End-to-End Accuracy vs Latency" width="100%" />
</p>

### Verified SpecTTS Co-Design Highlights (`benchmarks/results/spec_tts_local.json`)

Reproduce via `antares-lab bench-spec-tts --config configs/spec_tts_local.yaml` (PyTorch `2.15.0`, `MPS Backend`, `float32`, `seed=42`; 7B-class CUDA recipe in `benchmarks/cloud_gpu/run_spec_tts_h100.sh`):

| Co-Design Dimension | Verified Metric (`v0.5.0` Measured) | Baseline / Comparison |
| :--- | :--- | :--- |
| **Lossless Rejection Sampling** | Analytical L1 **`1.14e-07`**, MC TV **`0.0086`** (**`52.3×`** drop), **100.0% greedy exact** | Raw draft-vs-target TV `0.4500`; theoretical `0.5500` vs empirical `0.5485` |
| **Multi-Exit Self-Distillation** (`Suite A1`, `E=2/12`) | Acceptance **`71.8%`**, **`4.36 tok/round`**, **`2.45×`** layer-step savings | Standard CE `19.0%` (`1.06×`); Selective Skip `34.6%` (`1.47×`) |
| **Wall-Clock Throughput Peak** (`Suite A2`, `529.84M`) | **`1.93×`** real wall-clock (`105.98 vs 54.90 tok/s`, `452.9 vs 874.3 ms`), `E=3/12 K=8`, **`0` aux weights** | Classic inverted-U on `E=2/12` (peaks `1.59×` at `K=6`, drops `1.37×` at `K=8`) |
| **Neural PRM Test-Time Scaling** (`Suite B`, `3,840` rollouts) | **`PRM Weighted Majority (min)`**: **`45.3% → 85.8%`** (`+40.5 pp`), **`0.3 μs/traj`** PRM cost | Majority Vote stalls `45.0%`; ORM `last` stalls `50.0%`; Compute-Opt avg `N=12` adds **`+1.0 pp`** (`83.1%`) |
| **Joint `SpecTTS` Frontier** (`Suite C`) | **`1.93×`** faster at `N=32` (`27.98 s → 14.49 s`), **`+12.6 pp`** at matched `~1.8 s` (`71.4%` vs `58.8%`) | Zero quality loss vs. Vanilla PRM (`85.8%` at `N=32`) |

---

## 4. Native Sparse Attention (`NSA`) & `Sink-KIVI` Co-Design (`antares_lab.generative.sparse_attention`) — v0.3

> Full mathematical causality invariants, GQA hardware tiling, `G = l'` paged KV-cache alignment & honest scope boundaries: **[Architecture Blueprint RFC (English)](docs/architecture/native-sparse-attention.md)** | **[架构蓝图 RFC (简体中文)](docs/architecture/native-sparse-attention.zh-CN.md)**

Following the hardware-aligned three-branch Native Sparse Attention paradigm (Yuan et al., 2025), `antares_lab.generative.sparse_attention` combines three exact causal branches fused by per-head learnable sigmoid gates (`BranchGateMLP`):

1. **Overlapping Compressed Coarse Branch (`TokenCompressor`)**: Learnable intra-block positional MLP with block-mean residual (`l = 32, d = 16`) compresses global history and emits free routing scores $p_t^{\text{cmp}}$ whose overlapping stride bridges selection-block boundaries.
2. **GQA-Shared Selected Fine Block Branch (`selected_block_attention`)**: Maps $p_t^{\text{cmp}}$ via an exact probability-conserving fractional token-overlap matrix $M \in \mathbb{R}^{N_{\text{cmp}} \times N_{\text{slc}}}$, aggregates scores across all $G = H_q / H_{kv}$ heads in each KV group, pins initial anchor and local blocks, and gathers fine blocks (`l' = 64`) once per KV group with exact token-level causality.
3. **Chunked Local Sliding Window Branch (`sliding_window_attention`)**: Preserves recent high-frequency context in $O(S_q \cdot w)$ memory with zero $O(S^2)$ mask materialization.
4. **Orthogonal `NSA × Sink-KIVI` Co-Design (`G = l' = 64`)**: Composes active decode token sparsity (`5.34×`) directly with real `uint8` bit-packed `Sink-KIVI` KV storage compression (`3.41×` at 4-bit, `5.87×` at 2-bit) for **`18.21×`–`31.36×` effective decode KV bandwidth reduction**.

<p align="center">
  <img src="docs/sparse_attention_frontier.png" alt="Native Sparse Attention Scaling, NIAH Block-Boundary Retrieval and Joint NSA x Sink-KIVI Co-Design Frontier" width="100%" />
</p>

### Suite A · Batched Decode Scaling & NIAH Retrieval (`B = 16`, 8:1 GQA `32:4`, `D_head = 64`, `benchmarks/results/sparse_attn_local.json`)

Reproduce via `antares-lab bench-sparse --config configs/sparse_attn_local.yaml` (PyTorch `2.15.0`, `MPS Backend`, `float16`, `seed=42`, NSA `l=32, d=16, l'=64, n=6, w=128`):

| Context `S` | Method | Decode Median / P95 (ms) | Speedup | Active Decode KV | Decode KV Red. | Attn Cos ↑ | Rel L2 ↓ | NIAH Recall ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | `dense_sdpa` | 2.431 / 2.885 | 1.00× | 1024 | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 1024 | `block_topk` | 1.466 / 1.746 | 1.66× | 400 | 2.56× | 0.9324 | 0.1626 | 69.4% |
| 1024 | **`nsa_3branch`** | **1.840 / 2.095** | **1.32×** | **575** | **1.78×** | **0.9743** | **0.0955** | **90.3%** |
| 2048 | `dense_sdpa` | 4.613 / 4.713 | 1.00× | 2048 | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 2048 | `block_topk` | 1.662 / 1.843 | 2.78× | 416 | 4.92× | 0.9228 | 0.1696 | 73.6% |
| 2048 | **`nsa_3branch`** | **1.995 / 2.247** | **2.31×** | **639** | **3.21×** | **0.9650** | **0.1124** | **91.7%** |
| 4096 | `dense_sdpa` | 9.106 / 9.499 | 1.00× | 4096 | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 4096 | `sliding_window` | 0.443 / 0.460 | 20.57× | 128 | 32.00× | 0.0854 | 1.2841 | 0.0% |
| 4096 | `block_topk` | 2.013 / 2.241 | 4.53× | 448 | 9.14× | 0.9012 | 0.1904 | 75.0% |
| 4096 | **`nsa_3branch`** | **2.323 / 2.558** | **3.92×** | **767** | **5.34×** | **0.9668** | **0.1757** | **94.4%** |

### Suite C · Joint `NSA 3-Branch × Sink-KIVI` Co-Design Frontier (`S = 4096`, 16-Layer GQA, `G = 64 = l'`)

| Co-Design Configuration | Eff. Bits | 16L KV (MiB) | Storage Comp. | Active Sparsity | Eff. Decode BW Red. | Attn Cos ↑ | Rel L2 ↓ | NIAH Recall ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense SDPA · FP16 | 16.00 | 64.00 (-0.0%) | 1.00× | 1.00× | 1.00× | 1.0000 | 0.0000 | 100.0% |
| NSA 3-Branch · FP16 | 16.00 | 64.00 (-0.0%) | 1.00× | 5.34× | 5.34× | 0.9668 | 0.1757 | 94.4% |
| NSA × Naive Per-Token 4-bit | 4.50 | 18.00 (-71.9%) | 3.56× | 5.34× | 18.99× | 0.9407 | 0.3336 | 91.7% |
| **NSA × Sink-KIVI 4-bit (Sweet Spot)** | **4.69** | **18.76 (-70.7%)** | **3.41×** | **5.34×** | **18.21×** | **0.9631** | **0.2283** | **94.4%** |
| NSA × Naive Per-Token 2-bit | 2.50 | 10.00 (-84.4%) | 6.40× | 5.34× | 34.18× | 0.1717 | 1.2923 | 80.6% |
| **NSA × Sink-KIVI 2-bit (Extreme)** | **2.72** | **10.90 (-83.0%)** | **5.87×** | **5.34×** | **31.36×** | **0.8845** | **0.6187** | **94.4%** |

> **Key Takeaways**: (1) At `S = 4096`, **NSA** accelerates batched decode by **3.92×** (`9.11 ms → 2.32 ms`, `5.34×` fewer active KV tokens) while maintaining **94.4% NIAH recall / 0.9668 cosine**; on boundary-straddling depths (`25%* / 55%* / 85%*`), overlapping compression rescues **`+38.9 pp`** recall over non-overlapping `Block Top-K` (`91.7%` vs `52.8%`), while `Sliding Window` drops to `0.0%`. (2) Aligning **`Sink-KIVI` `G = 64 = l'`** delivers **`18.21×` effective decode KV bandwidth reduction** (`64.0 → 18.8 MiB`) at identical **`94.4%` recall** and `0.9631` cosine — whereas naive 2-bit collapses to `Cos = 0.1717` under persistent K-channel outliers and `Sink-KIVI 2-bit` restores `0.8845` cosine / `94.4%` recall at `31.36×` effective decode BW reduction.

---

## 5. Million-Scale End-to-End Generative Recommendation Agent (`antares_lab.rec_agent`) — v0.2 → v0.4

> Full industrial system design, 1M CSR/Bitset Trie & ETEGRec co-design measurements, P99 ≤ 80 ms serving latency budget & GRPO reward-hacking playbook: **[Architecture Blueprint RFC (English)](docs/architecture/generative-rec-agent.md)** | **[架构蓝图 RFC (简体中文)](docs/architecture/generative-rec-agent.zh-CN.md)**

Inspired by 2025–2026 unified generative recommenders (OneRec-V2 / OneRec-Think / ETEGRec / KDD-2026 STATIC), `antares_lab.rec_agent` replaces fragmented multi-stage retrieve-and-rank funnels with a verifiable end-to-end agentic stack — now scaled in **`v0.4`** to million-item catalogs and long-history quantized serving:

1. **Multi-Level RQ-VAE Semantic ID Tokenizer & ETEGRec Alignment (`rq_vae.py` + `etegrec.py`)**: Compresses dense item embeddings into hierarchical discrete Semantic IDs `(c0, c1, c2, d)` using K-Means++ initialization, EMA codebook updates, **Dead-Code Revival** (100% codebook utilization), plus **`v0.4` ETEGRec alternating tokenizer–policy alignment** ($\mathcal{L}_{\text{SIA}}$ symmetric KL + $\mathcal{L}_{\text{PSA}}$ InfoNCE).
2. **Million-Scale Compressed CSR/Bitset Prefix-Trie (`trie.py` + `compressed_trie.py`)**: Enforces 100% valid catalog generation (`Valid-SID = 1.000`); **`v0.4`** adds vectorized `np.lexsort` CSR + hybrid dense top-level tables + 3-level `uint64` `CatalogBitset` (**`25.69 MiB` for 1M SIDs**, **49.6× smaller** than 10K pointer Trie, **`5.61 ms`** live 50K OOS toggle with zero rebuild).
3. **Long-History `rec_agent × Sink-KIVI` KV Serving (`kv_serving.py`)**: **`v0.4`** directly bridges Track 1 (`Sink-KIVI`) and Track 3, preserving `<BOS>` anchors + active session/`<THINK>` in FP16 while bit-packing lifetime behavior history into 4-bit/2-bit `uint8` (**`5.90×` decode speedup** and **`3.08×`–`4.95×` KV compression** at `S = 2048`).
4. **Verifiable Multi-Objective GRPO Post-Training & Agentic Reflection (`trainer.py` + `rewards.py` + `agent.py`)**: Directly invokes **`antares_lab.decision.GRPOOptimizer`** (`G=8`, DAPO Clip-Higher `0.20/0.28`, Schulman-$k_3$ KL) and combines `UserPreferenceMemory`, `<THINK>` `IntentPlanner`, catalog tools, and bounded self-reflection (`max_reflections=1`).

<p align="center">
  <img src="docs/rec_agent_scale_codesign.png" alt="Antares Lab v0.4 Rec-Agent Scale Co-Design: 1M CSR/Bitset Trie, Long-History Sink-KIVI Serving, and ETEGRec Alignment" width="100%" />
</p>

### v0.4 Scale Co-Design Benchmark (`benchmarks/results/rec_agent_scale_local.json`)

Reproduce in ~21 seconds via `antares-lab bench-rec-scale --config configs/rec_agent_scale_local.yaml` (PyTorch `2.15.0`, `MPS Backend`, `float16`, `seed=42`):

| Co-Design Dimension | Verified Metric (`v0.4.0` Measured) | Baseline / Comparison |
| :--- | :--- | :--- |
| **1M-SID CSR/Bitset Trie** (`Suite A`) | **`25.69 MiB`** (`26.94 B/item`), build **`43.5 ms`**, 50K OOS toggle **`5.61 ms`**, query **`22.2 μs`** | **49.6× smaller** & **43.8× faster build** than full pointer Trie at `10K` (`22.55 MiB`) |
| **Long-History `Sink-KIVI 4-bit + CSR`** (`Suite B`, `S=2048`) | **`21.18 ms`** (**5.90×** speedup), **`166.2 MiB`** (**3.08×** KV comp.), Cos **`1.0000`**, Rel L2 **`0.00097`**, Top-10 **`98.3%`** | Uncached `125.0 ms` / `511.8 MiB`; **2.9× lower L2 error** than Naive 4-bit (`0.00282`) |
| **Long-History `Sink-KIVI 2-bit + CSR`** (`Suite B`, `S=2048`) | **`21.67 ms`** (**5.77×** speedup), **`103.3 MiB`** (**4.95×** KV comp.), Cos **`0.99996`**, Rel L2 **`0.00839`**, Top-10 **`95.8%`** | **6.7× lower L2 error** & **`+3.3 pp`** Top-10 overlap vs. Naive 2-bit (`0.05607`, `92.5%`) |
| **ETEGRec Alternating + `Sink-KIVI 4-bit`** (`Suite C`, 120 steps) | **NDCG@10 `0.3497`**, **Recall@10 `0.2875`**, **100% Valid-SID & Compliance** | Beats Decoupled Frozen RQ-VAE (`0.3451` / `0.2792`) and Simultaneous Joint (`0.3173`, `92.6%` SID drift) |

<p align="center">
  <img src="docs/rec_agent_ablation.png" alt="GRPO Post-Training Curve and 5-System End-to-End Generative Recommendation Ablation" width="100%" />
</p>

### Verified 5-System Ablation Results (`benchmarks/results/rec_agent_local.json`)

Reproduce in ~30 seconds with `antares-lab bench-rec --config configs/rec_agent_local.yaml` (PyTorch `2.15.0`, `MPS Backend`, 512 catalog items, 96 cold-start holdouts, 1,800 train / 160 val / 220 test sessions, `seed=42`):

| System | NDCG@10 ↑ | Recall@10 ↑ | Valid-SID ↑ | Hard Compliance ↑ | Cold-Start R@10 ↑ | Diversity ↑ | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Popularity + Co-Vis` | 0.3502 | 0.2500 | 1.0000 | 0.5968 | 0.0000 | 0.4969 | 0.15 |
| `SFT (Unconstrained)` | 0.2721 | 0.2117 | 0.9259 | 0.4909 | 0.0023 | 0.1901 | 7.78 |
| `SFT + Prefix-Trie` | 0.2835 | 0.2212 | 1.0000 | 0.5155 | 0.0064 | 0.2004 | 12.14 |
| `SFT + Trie + GRPO` | 0.3704 | 0.2674 | 1.0000 | 0.7027 | 0.0962 | 0.2148 | 8.32 |
| **`Rec-Agent (Full)`** | **0.4963** | **0.3068** | **1.0000** | **1.0000** | **0.8095** | **0.4736** | **22.46** |

> **Key Takeaways**: (1) Unconstrained SID SFT hallucinates invalid catalog IDs (`7.4%` invalid); Prefix-Trie eliminates hallucination (`100%` valid). (2) Pure **GRPO** policy alignment (`SFT + Trie + GRPO`) raises test `NDCG@10` by **+30.7%** (`0.2835 → 0.3704`), overtakes Popularity/Co-Vis, and boosts cold-start recall **15×** solely in policy weights. (3) The full **Rec-Agent** achieves **0.4963 NDCG@10**, **100.0% hard constraint compliance (0 violations across 2,200 slots)**, and **81.0% cold-start recall** at **20.24 ms median / 31.12 ms P95** end-to-end latency. Plug-in `MovieLensAdapter` and `AmazonReviewsAdapter` + `configs/rec_agent_cuda.yaml` are included for real-dataset GPU runs.

---

## 6. Sink-Aware Asymmetric KV-Cache Quantization & `DivMerge` Co-Design (`antares_lab.generative.kv_quant`) — v0.2

LLM/VLM Key caches exhibit persistent **channel-level outliers** while Value caches exhibit **token-level outliers**, and the initial attention-sink tokens absorb >40% of softmax attention mass. `AsymmetricKVQuantizer` implements **real `uint8` bit-packed 2/4/8-bit quantization** (per-channel grouped Keys + per-token grouped Values) with exact FP16 preservation on attention-sink and recent-window tokens — and composes directly with `DivMerge`'s `log(token_weights)` proportional attention.

<p align="center">
  <img src="docs/kv_quant_codesign.png" alt="Long-Context KV-Cache Quantization Ablation and Joint DivMerge x Sink-KIVI Co-Design Frontier" width="100%" />
</p>

### Suite A · Long-Context KV Quantization (`S = 2048`, 16-Layer GQA, `G = 32`, `benchmarks/results/kv_quant_local.json`)

| Method | Eff. Bits | KV Cache (MiB) | Compression | Attn Cos Sim ↑ | Rel L2 Err ↓ | Attn KL Div ↓ | Dequant+Attn (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp16_baseline` | 16.00 | 32.00 | 1.00× | 1.00000 | 0.00000 | 0.00000 | 1.196 |
| `naive_token_int4` | 5.00 | 10.00 | 3.20× | 0.76735 | 0.87386 | 0.74069 | 1.021 |
| `naive_token_int2` | 3.00 | 6.00 | 5.33× | 0.50634 | 2.03426 | 7.12453 | 0.946 |
| `kivi_int4` | 5.00 | 10.00 | 3.20× | 0.99749 | 0.06789 | 0.00145 | 0.966 |
| `kivi_int2` | 3.00 | 6.00 | 5.33× | 0.93617 | 0.38650 | 0.04834 | 0.961 |
| **`sink_kivi_int4`** | **5.19** | **10.39** | **3.08×** | **0.99970** | **0.01863** | **0.00031** | **0.970** |
| **`sink_kivi_int2`** | **3.23** | **6.46** | **4.95×** | **0.99177** | **0.10081** | **0.00797** | **0.991** |

### Suite B · Joint `DivMerge × Sink-KIVI` Co-Design Frontier (`N = 1024 + 4 Sinks`, 16-Layer GQA, `G = 64`)

| Co-Design Configuration | KV Tokens | Eff. Bits | KV Cache (MiB) | Total KV Comp. | Query Attn Cos ↑ | Rel L2 Err ↓ | Prefill Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (100% Tokens · FP16) | 1028 | 16.00 | 16.06 (-0.0%) | 1.00× | 1.00000 | 0.00000 | 1.00× |
| DivMerge 50% · FP16 | 516 | 16.00 | 8.06 (-49.8%) | 1.99× | 0.99981 | 0.03952 | 1.79× |
| Sink-KIVI 4-bit (100% Tokens) | 1028 | 4.64 | 4.65 (-71.0%) | 3.45× | 0.99995 | 0.00816 | 1.00× |
| DivMerge 50% × Sink-KIVI 4-bit | 516 | 4.77 | 2.40 (-85.0%) | 6.68× | 0.99965 | 0.04468 | 1.79× |
| **DivMerge 25% × Sink-KIVI 4-bit (Sweet Spot)** | **260** | **5.04** | **1.28 (-92.0%)** | **12.56×** | **0.99906** | **0.06466** | **3.04×** |
| DivMerge 50% × Sink-KIVI 2-bit | 516 | 2.82 | 1.42 (-91.2%) | 11.31× | 0.97951 | 0.15375 | 1.79× |
| **DivMerge 25% × Sink-KIVI 2-bit (Extreme)** | **260** | **3.13** | **0.79 (-95.1%)** | **20.21×** | **0.98036** | **0.15645** | **3.04×** |

> **Co-Design Insight**: **`DivMerge 25% × Sink-KIVI 4-bit`** (`12.56×` KV compression, `3.04×` prefill speedup, `0.9991` attention cosine) **strictly Pareto-dominates** `DivMerge 50% × Sink-KIVI 2-bit` (`11.31×`, `1.79×`, `0.9795`) across memory, latency, and fidelity simultaneously — aggressive token merging paired with 4-bit KV quantization beats moderate pruning with 2-bit quantization.

---

## 7. Training-Free VLM Vision Token Pruning & `DivMerge` (`antares_lab.generative.vision_token_pruning`) — v0.1

`DivMergePruner` runs a vectorized two-stage training-free compression pass over any visual feature sequence $X \in \mathbb{R}^{B \times N \times D}$:
1. **Batched Saliency × Cosine-Diversity (MMR) Anchor Selection** combining normalized saliency, cosine novelty, and cluster density.
2. **Weighted Cosine Residual Token Merging** folding pruned tokens above gate $\tau$ into nearest anchors with normalized mass $m_a$ for proportional attention.

<p align="center">
  <img src="docs/pareto_frontier.png" alt="Pareto Frontier: Speedup vs Representation Fidelity on PyTorch MPS" width="100%" />
</p>

<p align="center">
  <img src="docs/token_retention_map.png" alt="2D Spatial Patch Retention and Residual Merge Heatmap" width="100%" />
</p>

### Measured Prefill & Fidelity Summary (`N = 1024`, 16-Layer GQA, `benchmarks/results/vision_pruning_local.json`)

| Strategy | Keep | KV Cache (MiB) | E2E Median / P95 (ms) | Prefill Speedup | E2E Speedup | Pooled Cos ↑ | Query Attn Cos ↑ | Query Rel L2 ↓ | FG Recall ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline (Uncompressed)* | 100% | 16.00 (-0%) | 53.25 / 53.45 | 1.00× | 1.00× | 1.0000 | 1.0000 | 0.0000 | 100.0% |
| `uniform_stride` | 50% | 8.00 (-50%) | 26.57 / 26.91 | 2.05× | 2.00× | 0.9992 | 0.9863 | 0.1218 | 49.7% |
| `attention_saliency` | 50% | 8.00 (-50%) | 26.41 / 26.57 | 2.04× | 2.02× | 0.8262 | 0.9975 | 0.0759 | 100.0% |
| **`div_merge`** | **50%** | **8.00 (-50%)** | **29.95 / 30.29** | **2.02×** | **1.78×** | **1.0000** | **0.9998** | **0.0743** | **100.0%** |
| `uniform_stride` | 25% | 4.00 (-75%) | 13.87 / 13.91 | 3.91× | 3.84× | 0.9978 | 0.9707 | 0.2080 | 24.0% |
| `norm_saliency` | 25% | 4.00 (-75%) | 13.90 / 13.99 | 3.91× | 3.83× | 0.6654 | 0.8970 | 0.3417 | 63.8% |
| `attention_saliency` | 25% | 4.00 (-75%) | 14.06 / 16.13 | 3.90× | 3.79× | 0.3386 | 0.7495 | 0.3806 | 76.6% |
| **`div_merge`** | **25%** | **4.00 (-75%)** | **17.72 / 17.85** | **3.81×** | **3.01×** | **0.9998** | **0.9972** | **0.1239** | **67.4%** |

---

## Quickstart

### Installation (`uv` recommended)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Install as an Agent Skill

```sh
npx skills add antares-ethan/antares-lab --skill antares-lab
```

### Reproduce All Nine Benchmarks via CLI

```bash
# Inspect resolved accelerator (CUDA -> MPS -> CPU)
antares-lab info

# 1. AI-Driven HW/SW Kernel Co-Design: Fused Sink-KIVI, Equivalence Gate & Arbor Search (v0.7)
antares-lab bench-kernels --config configs/kernel_codesign_local.yaml

# 2. Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Pruning x Sink-KIVI (v0.6)
antares-lab bench-vlm-dynamic --config configs/dynamic_progressive_local.yaml

# 3. GLM-5.4 Loop Transformer 48h Study (Progressive Gating x Hybrid KV x Loop Self-Spec)
antares-lab bench-loop --config configs/glm54_loop_local.yaml

# 4. SpecTTS Co-Design: Layer-Skip Self-Speculative x Neural PRM Test-Time Scaling (v0.5)
antares-lab bench-spec-tts --config configs/spec_tts_local.yaml

# 5. Million-Scale Rec-Agent Co-Design: 1M CSR Trie x Sink-KIVI x ETEGRec (v0.4)
antares-lab bench-rec-scale --config configs/rec_agent_scale_local.yaml

# 6. Native Sparse Attention (NSA) Scaling, NIAH & Sink-KIVI Co-Design (v0.3)
antares-lab bench-sparse --config configs/sparse_attn_local.yaml

# 7. VLM Vision Token Pruning & DivMerge Pareto + 2D Map
antares-lab bench --config configs/local_mps.yaml

# 8. Sink-Aware KV-Cache Quantization & DivMerge x Sink-KIVI Co-Design
antares-lab bench-kv --config configs/kv_quant_local.yaml

# 9. End-to-End Generative Recommendation Agent (RQ-VAE -> SFT -> GRPO -> Agent)
antares-lab bench-rec --config configs/rec_agent_local.yaml

# Scale to CUDA A100/H100/B200 clusters (see benchmarks/cloud_gpu/ for cost-bounded scripts)
antares-lab bench-kernels --config configs/kernel_codesign_cuda.yaml
antares-lab bench-vlm-dynamic --config configs/dynamic_progressive_cuda.yaml
antares-lab bench-loop --config configs/glm54_loop_cuda.yaml
antares-lab bench-spec-tts --config configs/spec_tts_cuda.yaml
antares-lab bench-rec-scale --config configs/rec_agent_scale_cuda.yaml
antares-lab bench-sparse --config configs/sparse_attn_cuda.yaml
antares-lab bench --config configs/cuda_a100_7b.yaml
antares-lab bench-rec --config configs/rec_agent_cuda.yaml
```

### Composable PyTorch API Snippets

```python
import torch
from antares_lab import (
    ArborKernelSearchOptimizer,
    CandidateTrajectory,
    DivMergePruner,
    EntropyDynamicBudgetAllocator,
    FusedAttentionSchedule,
    HuggingFaceVisionPrunerHook,
    LayerSkipCausalLM,
    LayerSkipSpecConfig,
    ProgressiveVLMPrefillStack,
    QuantizedKVCache,
    SelfSpeculativeDecoder,
    SpeculativeDecodeConfig,
    TokenBudget,
    allocate_compute_optimal_budget,
    build_kv_quantizer,
    build_progressive_schedule,
    build_sparse_attention,
    estimate_fused_attention_roofline,
    fused_sink_kivi_decode_attention,
    plan_dynamic_image_slices,
    synthesize_triton_sink_kivi_kernel,
    weighted_majority_vote,
)

# 0. AI-Driven HW/SW Kernel Co-Design: Zero-Materialization Sink-KIVI & Triton Synthesis (v0.7)
sched_k = FusedAttentionSchedule(block_n=64, block_d=64, split_kv=16, use_dot_fma_fusion=True)
roof = estimate_fused_attention_roofline(
    sched_k,
    batch_size=2,
    num_q_heads=32,
    num_kv_heads=4,
    q_len=1,
    seq_len=16384,
    head_dim=64,
    bits=4,
    hardware="h100_sxm",
)
triton_art = synthesize_triton_sink_kivi_kernel(
    sched_k, bits=4, head_dim=64, group_size=32, hardware="h100_sxm"
)
assert triton_art.lint_report.passed and triton_art.lint_report.unmasked_loads == 0

# 1. Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Prefill (v0.6)
slices = plan_dynamic_image_slices([(560, 560), (1120, 1120)], tile_max_tokens=576)
sched = build_progressive_schedule(
    num_layers=8, final_keep_ratio=0.35, preset="hybrid_dynamic_pyramid"
)
vlm_stack = ProgressiveVLMPrefillStack(num_layers=8, hidden_dim=256, num_heads=8).eval()
# vlm_out = vlm_stack(vision_tokens, text_prefix=prefix, text_suffix=suffix, schedule=sched, slices=slices)

# 2. Layer-Skip Self-Speculative Decoding (Zero Auxiliary Model, Exact Lossless Verification)
spec_model = LayerSkipCausalLM(
    LayerSkipSpecConfig(vocab_size=256, hidden_dim=128, num_layers=8, num_heads=4, exit_layer=3)
).eval()
decoder = SelfSpeculativeDecoder(spec_model)
spec_res = decoder.generate_speculative(
    torch.tensor([1, 2, 3, 4]), max_new_tokens=32, config=SpeculativeDecodeConfig(gamma=5)
)

# 3. Neural PRM Weighted Majority & Compute-Optimal Budget Allocation
decision = weighted_majority_vote(
    [
        CandidateTrajectory(trajectory_id=0, answer="42", step_scores=(0.96, 0.91, 0.94)),
        CandidateTrajectory(trajectory_id=1, answer="17", step_scores=(0.95, 0.12, 0.88)),
    ],
    aggregation="min",
)
per_prompt_n = allocate_compute_optimal_budget([0.1, 0.5, 0.9], total_budget=36, min_budget=2)

# 4. Three-Branch Native Sparse Attention (NSA) drop-in Transformer layer
nsa = build_sparse_attention("nsa_compact", hidden_dim=256, num_heads=8, num_kv_heads=2)
out = nsa(torch.randn(2, 512, 256), return_details=True)  # exact causal + sparsity stats

# 5. Vision Token Pruning + Drop-in HuggingFace Hook & Sink-KIVI KV Quantization
pruner = DivMergePruner(saliency_weight=0.55, merge_threshold=0.35)
hook = HuggingFaceVisionPrunerHook(
    pruner=pruner, budget=TokenBudget(keep_ratio=0.50), preserve_prefix_tokens=1
)
cache = QuantizedKVCache(build_kv_quantizer("sink_kivi_int4"))
```

```python
from antares_lab import (
    AmazonReviewsAdapter,
    CompressedSemanticIDTrie,
    ETEGRecJointTrainer,
    GenerativeRecAgent,
    MovieLensAdapter,
    kv_cached_constrained_beam_search,
)
from antares_lab.rec_agent import StructuredRecBenchmark

# Run offline deterministic benchmark or plug in local MovieLens / Amazon Reviews files:
split = StructuredRecBenchmark().build()
# split = MovieLensAdapter("/path/to/ml-1m").load()
# split = AmazonReviewsAdapter("/path/to/reviews.jsonl", "/path/to/meta.jsonl").load()
# Build million-scale compressed CSR/Bitset Trie & serve long histories via Sink-KIVI:
# csr_trie = CompressedSemanticIDTrie.from_index(sid_index, vocab)
# cands, telemetry = kv_cached_constrained_beam_search(model, prompt_ids, csr_trie, quantizer="sink_kivi_int4")
```

---

## Repository Structure

```text
antares-lab/
├── configs/
│   ├── kernel_codesign_local.yaml          # v0.7 HW/SW kernel co-design local benchmark
│   ├── kernel_codesign_cuda.yaml           # Scaled 7B/70B GQA D=128 FP16 CUDA+Triton config
│   ├── local_mps.yaml                      # Vision token pruning local MPS/CPU benchmark
│   ├── cuda_a100_7b.yaml                   # 7B+ VLM CUDA ablation config
│   ├── dynamic_progressive_local.yaml      # v0.6 Multi-image dynamic & progressive VLM benchmark
│   ├── dynamic_progressive_cuda.yaml       # Scaled 7B-class (28L D=3584 FP16) VLM CUDA config
│   ├── kv_quant_local.yaml                 # Sink-KIVI & DivMerge co-design benchmark
│   ├── sparse_attn_local.yaml              # NSA scaling, NIAH & Sink-KIVI co-design benchmark
│   ├── sparse_attn_cuda.yaml               # Scaled 32-layer 16K CUDA NSA benchmark config
│   ├── rec_agent_local.yaml                # Local 3-stage RQ-VAE + SFT + GRPO Rec-Agent
│   ├── rec_agent_cuda.yaml                 # Large-scale CUDA Rec-Agent training config
│   ├── rec_agent_scale_local.yaml          # v0.4 1M CSR Trie x Sink-KIVI x ETEGRec benchmark
│   ├── rec_agent_scale_cuda.yaml           # Scaled 5M CSR Trie & S=4096 CUDA co-design config
│   ├── spec_tts_local.yaml                 # v0.5 Layer-Skip Self-Spec x Neural PRM TTS benchmark
│   ├── spec_tts_cuda.yaml                  # Scaled 7B-class (32L D=4096 FP16) CUDA SpecTTS config
│   ├── glm54_loop_local.yaml               # GLM-5.4 Loop Transformer 48h empirical benchmark
│   └── glm54_loop_cuda.yaml                # Scaled CUDA Loop Transformer benchmark config
├── benchmarks/
│   ├── bench_kernel_codesign.py            # v0.7 Fused Sink-KIVI, equivalence & Arbor search suite
│   ├── bench_vision_pruning.py
│   ├── bench_dynamic_progressive_pruning.py # v0.6 Multi-slice dynamic & progressive VLM suite
│   ├── bench_kv_quant.py
│   ├── bench_sparse_attention.py
│   ├── bench_rec_agent.py
│   ├── bench_rec_agent_scale.py            # v0.4 Million-scale rec_agent co-design benchmark
│   ├── bench_spec_tts.py                   # v0.5 Layer-Skip Self-Spec x PRM TTS co-design benchmark
│   ├── bench_loop_transformer.py           # GLM-5.4 Loop Transformer empirical analysis
│   ├── cloud_gpu/                          # Plug-and-play H100/A100/B200 scripts (<= $15/run)
│   └── results/                            # Real verified JSON outputs for all 9 suites
├── docs/
│   ├── kernel_codesign_frontier.png         # v0.7 HW/SW kernel co-design & Arbor search 4-panel chart
│   ├── dynamic_progressive_vlm_frontier.png # v0.6 Dynamic multi-slice & progressive VLM 4-panel chart
│   ├── glm54_loop_transformer_analysis.png  # GLM-5.4 Loop Transformer 48h 4-panel chart
│   ├── spec_tts_frontier.png                # v0.5 Layer-Skip Self-Spec x PRM TTS 4-panel chart
│   ├── rec_agent_scale_codesign.png         # v0.4 1M CSR Trie x Sink-KIVI x ETEGRec chart
│   ├── sparse_attention_frontier.png        # NSA decode scaling, NIAH & Sink-KIVI co-design chart
│   ├── pareto_frontier.png                  # DivMerge speedup-fidelity Pareto chart
│   ├── token_retention_map.png              # 24x24 spatial patch retention & merge map
│   ├── kv_quant_codesign.png                # Sink-KIVI ablation & 20.2x co-design frontier
│   ├── rec_agent_ablation.png               # GRPO learning curve & 5-system Rec-Agent ablation
│   └── architecture/
│       ├── hw-sw-kernel-codesign.md                 # AI-Driven HW/SW Kernel Co-Design RFC (EN, v0.7)
│       ├── hw-sw-kernel-codesign.zh-CN.md           # AI 驱动软硬件协同与融合算子 RFC (ZH, v0.7)
│       ├── dynamic-progressive-vlm-pruning.md       # Dynamic & Progressive VLM RFC (EN, v0.6)
│       ├── dynamic-progressive-vlm-pruning.zh-CN.md # 多图动态与渐进式 VLM 剪枝 RFC (ZH, v0.6)
│       ├── glm54-loop-transformer-48h-report.md     # GLM-5.4 48h Loop Report (EN)
│       ├── glm54-loop-transformer-48h-report.zh-CN.md # GLM-5.4 48h 复盘报告 (ZH)
│       ├── self-speculative-tts.md                  # SpecTTS Co-Design RFC (EN, v0.5)
│       ├── self-speculative-tts.zh-CN.md            # SpecTTS 协同设计 RFC (ZH, v0.5)
│       ├── native-sparse-attention.md               # NSA & Sink-KIVI Co-Design RFC (EN)
│       ├── native-sparse-attention.zh-CN.md         # NSA 与 Sink-KIVI 协同设计 RFC (ZH)
│       ├── generative-rec-agent.md                  # Industrial Architecture Blueprint RFC (EN, v0.4)
│       └── generative-rec-agent.zh-CN.md            # 端到端生成式推荐智能体架构蓝图 RFC (ZH, v0.4)
├── src/antares_lab/
│   ├── cli.py                              # `info`, `bench`, `bench-kernels`, `bench-vlm-dynamic`, `bench-kv`, `bench-sparse`, `bench-rec`, `bench-rec-scale`, `bench-spec-tts`, `bench-loop`
│   ├── core/                               # Device resolver, seeding, synced profiler, reporters
│   ├── decision/                           # GRPOOptimizer + k3 KL, ProcessRewardScorer & TTS verifiers
│   ├── kernels/                            # v0.7 Fused Sink-KIVI/SDPA, Triton synthesizer + AST linter, differential verifier, Arbor UCB1 search
│   ├── generative/
│   │   ├── vision_token_pruning/           # DivMerge, dynamic multi-slice allocator, progressive prefill stack, HF hook
│   │   ├── kv_quant/                       # Real bit-packed Sink-KIVI quantizer & GQA cache
│   │   ├── sparse_attention/               # Three-branch NSA, GQA selection, NIAH & Sink-KIVI co-design
│   │   └── speculative/                    # Layer-Skip Self-Speculative, Loop Transformer & SpecTTS suite
│   └── rec_agent/                          # RQ-VAE, CSR/Bitset Trie, ETEGRec, Sink-KIVI serving, GRPO, Agent
└── tests/                                  # 280+ unit, kernel synthesis, dynamic VLM, Loop, SpecTTS, NSA, CSR Trie, ETEGRec, GRPO & CLI tests
```

---

## Research Roadmap

- **Track 1 — Generative Efficiency (`antares_lab.generative`)**
  - [x] **v0.1**: `DivMerge` training-free VLM vision token pruning & residual merging + `HuggingFaceVisionPrunerHook`.
  - [x] **v0.2**: `Sink-KIVI` real bit-packed 2/4/8-bit asymmetric KV-cache quantization + `DivMerge × Sink-KIVI` co-design frontier.
  - [x] **v0.3**: **Native Sparse Attention (`NSA`)** three-branch dynamic sparse attention (overlapping compressed coarse + GQA-shared selected fine blocks + chunked sliding window + learnable sigmoid gates) + `NSA × Sink-KIVI` `G = l'` co-design (`18.21×` eff. decode BW) + bilingual Architecture Blueprint RFC.
  - [x] **v0.5**: **SpecTTS** — Zero-auxiliary-model Layer-Skip Self-Speculative Decoding (exact lossless rejection sampling + KV/hidden reuse, `1.93×` wall-clock speedup) × Neural `ProcessRewardScorer` Test-Time Compute Scaling (`45.3% → 85.8%`, `+12.6 pp` equal-latency gain) + GLM-5.4 Loop Transformer 48h empirical report + bilingual RFCs & 7B-class CUDA recipes.
  - [x] **v0.6**: **Dynamic Multi-Slice Token Budgeting & Cross-Layer Progressive VLM Pruning** — Qwen2.5-VL native tiling + 4D entropy water-filling (`+35.9 pp` FG recall, `100%` at 50%), `Hybrid Dynamic + Pyramid` progressive prefill (`1.48×–1.83×` TTFT speedup, `90.3%` FG recall vs `1.7%` FastV collapse), cumulative `DivMerge` mass conservation & `Progressive × Sink-KIVI` (`6.16×–7.54×` 4-bit / `11.18×` 2-bit KV compression) + bilingual RFC & H100 recipe.
  - [x] **v0.7**: **AI-Driven HW/SW Kernel Co-Design (`antares_lab.kernels`)** — Zero-materialization `Sink-KIVI` fused decode (`128.0×` scratchpad cut, `1.49e-07` worst error, `DivMerge` + Dot-FMA + recomputation backward), schedule-specialized Triton `@triton.jit` synthesizer + deterministic AST/SRAM safety linter, `29/29` differential numerical equivalence + `4/4` adversarial reward-hacking rejection, verifier-gated Arbor UCB1 search (`28.45×–30.76×` H100 / `14.89×–15.20×` B200 16K roofline, `11/11` masked loads), bilingual RFC, `antares-lab bench-kernels` CLI & H100/B200 Triton recipe.
  - [ ] **v0.8**: Formal/property verification × coding agent reliability benchmarks (long-horizon recovery, assertion integrity, sandbox invariants).
- **Track 2 & Track 3 — Decision RL & Generative Recommendation Agent (`antares_lab.decision`, `antares_lab.rec_agent`)**
  - [x] **v0.1**: Critic-free `GRPOOptimizer` (group-relative advantages, Dr. GRPO, Schulman-$k_3$ KL, DAPO Clip-Higher).
  - [x] **v0.2**: End-to-End Generative Recommendation Agent (`RQVAE` + Dynamic `SemanticIDTrie` + `GenerativeRecTransformer` + direct `GRPOOptimizer` post-training + `UserPreferenceMemory`/Tools/Reflection + bilingual Architecture RFC + MovieLens/Amazon adapters).
  - [x] **v0.4**: Million-scale **Compressed CSR/Bitset Prefix-Trie** (`25.69 MiB` for 1M SIDs, `5.61 ms` 50K OOS toggle) + **ETEGRec** alternating joint tokenizer–policy alignment + **`rec_agent × Sink-KIVI`** long-history serving (`5.90×` decode speedup, `3.08×`–`4.95×` KV compression) + `antares-lab bench-rec-scale` CLI & cloud GPU scripts.

---

## Verification & Quality Gates

```bash
ruff check .
ruff format --check .
pytest -v -W error
```

Licensed under the [MIT License](LICENSE).
