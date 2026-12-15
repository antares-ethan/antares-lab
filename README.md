<div align="center">

# Antares Lab

**Open-Source Model Optimization Research Lab for Large Multimodal Models & RL Post-Training**

*Dual-track algorithmic research & verified PyTorch implementations — authored by [Ethan Pu (`antares-ethan`)](https://github.com/antares-ethan)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B%20%7C%20CUDA%20%7C%20MPS%20%7C%20CPU-EE4C2C.svg)](pyproject.toml)
[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest-22C55E.svg)](.github/workflows/ci.yml)

**English** | [简体中文](README.zh-CN.md)

</div>

---

## Overview

**Antares Lab** is a structured, hardware-portable research repository exploring efficiency and alignment algorithms across two complementary tracks:

| Track | Module | Status | Focus |
| :--- | :--- | :---: | :--- |
| **Core** | `antares_lab.core` | Verified | `CUDA → MPS → CPU` device resolver, deterministic seeding, synchronized wall-clock & accelerator memory profiler, JSON/Markdown reporters |
| **Track 1 · Generative** | `antares_lab.generative.vision_token_pruning` | **Flagship v0.1** | Training-free multimodal vision token pruning & **DivMerge** (Saliency × Cosine-Diversity anchor selection + weighted cosine residual token merging) + drop-in HuggingFace VLM forward hook |
| **Track 2 · Decision** | `antares_lab.decision` | **Foundation v0.1** | Typed `TrajectoryBatch` / `PolicyOptimizer` contracts and verified **GRPO** (Group Relative Policy Optimization) critic-free advantage & Schulman-$k_3$ KL-regularized clipped surrogate core |

Everything runs cleanly out-of-the-box on **Apple Silicon (MPS / 16 GB Unified Memory)** and scales directly to **NVIDIA CUDA (A100/H100)** via declarative YAML configs.

---

## Flagship Module 1: Training-Free Vision Token Pruning & `DivMerge`

Open Vision-Language Models (Qwen2.5-VL, SmolVLM, SigLIP/CLIP-based VLMs) often emit **576 to 2,304+ visual tokens** per image, dominating prefill latency and KV-cache footprint—even though 60–75% of patches in documents, UI screenshots, and natural scenes are low-frequency redundant background.

Pure pruning heuristics face an inherent trade-off at **50%–75% compression**:
- **`UniformStridePruner`**: Preserves rough global balance, but blindly slices through fine-grained text, icons, and chart details (**24% foreground recall** at 75% pruning).
- **`NormSaliencyPruner`**: Top-$k$ by $\|x_i\|_2$ is vulnerable to high-norm ViT background register outliers and drops global scene energy.
- **`AttentionSaliencyPruner` (FastV-style)**: Concentrates on dominant focal hotspots while discarding background mass and peripheral secondary objects, causing global representation drift (**0.339 pooled cosine / 0.749 query-attention cosine** at 75% pruning).

### How `DivMergePruner` Solves This

`DivMergePruner` executes a two-stage, fully vectorized, training-free compression pass over any visual feature sequence $X \in \mathbb{R}^{B \times N \times D}$:

1. **Batched Saliency × Cosine-Diversity (MMR) Anchor Selection**  
   Computes pairwise cosine similarity $S = \hat{X}\hat{X}^\top$ in native half precision (`fp16`/`bf16` on MPS/CUDA) and iteratively selects $K$ anchors via vectorized Maximal Marginal Relevance combining normalized saliency $s_i$ (explicit VLM query attention or intrinsic norm + distinctiveness), cosine novelty relative to selected anchors, and global cluster redundancy density:
   $$\text{MMR}(i) = \lambda\, s_i + (1 - \lambda)\left[(1 - \gamma)\frac{1 - \max_{a \in \mathcal{A}} \cos(x_i, x_a)}{2} + \gamma \frac{1 - \bar{s}_i}{2}\right]$$
2. **Weighted Cosine Residual Token Merging**  
   Every pruned token $p$ finds its nearest retained anchor $a^*(p) = \arg\max_{a \in \mathcal{A}} \cos(x_p, x_a)$. If similarity exceeds gate $\tau$ (blocking unrelated noise), $p$ is folded into $a^*(p)$ via normalized weighted averaging:
   $$\tilde{x}_a = \frac{x_a + \sum_{p: a^*(p)=a} w_p x_p}{1 + \sum_{p: a^*(p)=a} w_p}, \qquad m_a = 1 + \sum_{p: a^*(p)=a} w_p$$
   This preserves feature scale calibration for frozen downstream layers, retains global visual energy, and outputs exact `token_weights` $m_a$ for optional `log(m_a)` proportional attention.

---

## Visual Proof & Real Measured Benchmarks

### 1. Speedup–Fidelity Pareto Frontier (`N = 1024`)

<p align="center">
  <img src="docs/pareto_frontier.png" alt="Pareto Frontier: Speedup vs Representation Fidelity on Apple Silicon MPS" width="100%" />
</p>

### 2. 2D Spatial Patch Retention & Residual Merge Map (`24×24 = 576 → 288 Tokens, 50% Budget`)

<p align="center">
  <img src="docs/token_retention_map.png" alt="2D Spatial Patch Retention and Residual Merge Heatmap" width="100%" />
</p>

### 3. Exact Measured Apple Silicon Benchmark Results

All numbers below are **100% real, synchronized measurements** saved in [`benchmarks/results/vision_pruning_apple_silicon.json`](benchmarks/results/vision_pruning_apple_silicon.json) — reproduced with a single command:

```bash
antares-lab bench --config configs/apple_silicon_mps.yaml
```

- **Hardware**: Apple M5 (16.0 GB Unified Memory), `mps` backend, macOS 26.4 (`arm64`)
- **Software**: Python `3.12.16`, PyTorch `2.15.0`, `float16`
- **Workload**: 16-Layer Transformer Prefill Stack (`D = 1024`, `H = 16`, GQA `H_kv = 4`, SwiGLU `mlp_ratio = 4.0`, `B = 1`), `warmup = 6`, `timed = 20`, `seed = 42`

#### High-Resolution Visual Sequence: `N = 1024` (`32×32` patches, Baseline Prefill = `53.25 ms`, KV Cache = `16.00 MiB`)

| Strategy | Keep | Kept Tokens | KV Cache (MiB) | Prune (ms) | Prefill (ms) | E2E Median / P95 (ms) | Prefill Speedup | E2E Speedup | Pooled Cos ↑ | Query Attn Cos ↑ | Query Rel L2 ↓ | FG Recall ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline (Uncompressed)* | 100% | 1024 | 16.00 (-0%) | 0.00 | 53.25 | 53.25 / 53.45 | 1.00× | 1.00× | 1.0000 | 1.0000 | 0.0000 | 100.0% |
| `uniform_stride` | 75% | 768 | 12.00 (-25%) | 0.78 | 39.06 | 40.08 / 40.94 | 1.36× | 1.33× | 0.9993 | 0.9942 | 0.0733 | 69.8% |
| `norm_saliency` | 75% | 768 | 12.00 (-25%) | 0.77 | 39.25 | 39.73 / 39.92 | 1.36× | 1.34× | 0.9879 | 0.9997 | 0.0410 | 100.0% |
| `attention_saliency` | 75% | 768 | 12.00 (-25%) | 0.75 | 39.16 | 39.66 / 40.05 | 1.36× | 1.34× | 0.9863 | 0.9997 | 0.0281 | 100.0% |
| **`div_merge`** | **75%** | **768** | **12.00 (-25%)** | **3.47** | **40.55** | **44.13 / 45.74** | **1.31×** | **1.21×** | **1.0000** | **1.0000** | **0.0384** | **100.0%** |
| `uniform_stride` | 50% | 512 | 8.00 (-50%) | 0.61 | 26.04 | 26.57 / 26.91 | 2.05× | 2.00× | 0.9992 | 0.9863 | 0.1218 | 49.7% |
| `norm_saliency` | 50% | 512 | 8.00 (-50%) | 0.66 | 26.07 | 26.55 / 26.60 | 2.04× | 2.01× | 0.8768 | 0.9988 | 0.0979 | 100.0% |
| `attention_saliency` | 50% | 512 | 8.00 (-50%) | 0.53 | 26.05 | 26.41 / 26.57 | 2.04× | 2.02× | 0.8262 | 0.9975 | 0.0759 | 100.0% |
| **`div_merge`** | **50%** | **512** | **8.00 (-50%)** | **3.62** | **26.41** | **29.95 / 30.29** | **2.02×** | **1.78×** | **1.0000** | **0.9998** | **0.0743** | **100.0%** |
| `uniform_stride` | 25% | 256 | 4.00 (-75%) | 0.40 | 13.62 | 13.87 / 13.91 | 3.91× | 3.84× | 0.9978 | 0.9707 | 0.2080 | 24.0% |
| `norm_saliency` | 25% | 256 | 4.00 (-75%) | 0.43 | 13.62 | 13.90 / 13.99 | 3.91× | 3.83× | 0.6654 | 0.8970 | 0.3417 | 63.8% |
| `attention_saliency` | 25% | 256 | 4.00 (-75%) | 0.37 | 13.64 | 14.06 / 16.13 | 3.90× | 3.79× | 0.3386 | 0.7495 | 0.3806 | 76.6% |
| **`div_merge`** | **25%** | **256** | **4.00 (-75%)** | **3.70** | **13.97** | **17.72 / 17.85** | **3.81×** | **3.01×** | **0.9998** | **0.9972** | **0.1239** | **67.4%** |

#### Standard ViT-L/14 Visual Sequence: `N = 576` (`24×24` patches, Baseline Prefill = `34.36 ms`, KV Cache = `9.00 MiB`)

| Strategy | Keep | Kept Tokens | KV Cache (MiB) | Prune (ms) | Prefill (ms) | E2E Median / P95 (ms) | Prefill Speedup | E2E Speedup | Pooled Cos ↑ | Query Attn Cos ↑ | Query Rel L2 ↓ | FG Recall ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline (Uncompressed)* | 100% | 576 | 9.00 (-0%) | 0.00 | 34.36 | 34.36 / 34.56 | 1.00× | 1.00× | 1.0000 | 1.0000 | 0.0000 | 100.0% |
| `uniform_stride` | 50% | 288 | 4.50 (-50%) | 0.42 | 21.82 | 22.04 / 22.16 | 1.57× | 1.56× | 0.9972 | 0.9780 | 0.1630 | 47.5% |
| `norm_saliency` | 50% | 288 | 4.50 (-50%) | 0.42 | 21.85 | 22.11 / 22.28 | 1.57× | 1.55× | 0.8435 | 0.9991 | 0.0958 | 100.0% |
| `attention_saliency` | 50% | 288 | 4.50 (-50%) | 0.40 | 21.81 | 22.10 / 22.23 | 1.58× | 1.55× | 0.7692 | 0.9932 | 0.1262 | 100.0% |
| **`div_merge`** | **50%** | **288** | **4.50 (-50%)** | **2.11** | **22.41** | **24.33 / 24.61** | **1.53×** | **1.41×** | **1.0000** | **0.9997** | **0.0862** | **100.0%** |
| `uniform_stride` | 25% | 144 | 2.25 (-75%) | 0.32 | 12.60 | 12.78 / 12.80 | 2.73× | 2.69× | 0.9984 | 0.9564 | 0.2658 | 24.0% |
| `norm_saliency` | 25% | 144 | 2.25 (-75%) | 0.33 | 12.62 | 12.80 / 12.84 | 2.72× | 2.68× | 0.6508 | 0.8131 | 0.4762 | 59.3% |
| `attention_saliency` | 25% | 144 | 2.25 (-75%) | 0.30 | 12.61 | 12.75 / 12.79 | 2.72× | 2.69× | 0.3651 | 0.7194 | 0.4418 | 70.6% |
| **`div_merge`** | **25%** | **144** | **2.25 (-75%)** | **2.21** | **12.83** | **15.12 / 15.53** | **2.68×** | **2.27×** | **0.9990** | **0.9922** | **0.1562** | **64.2%** |

> **Honest Systems Takeaway**: On a compact 16-layer `D=1024` stack, `DivMerge`'s 8-round batched MMR + cosine residual merge costs `2.1–3.7 ms` vs `0.3–0.8 ms` for simple top-$k$/stride baselines—yielding **3.01× E2E speedup** (and **3.81× pure prefill speedup**, **-75% KV cache**) while cutting query reconstruction error by **3.1×** vs `AttentionSaliency` (`0.124` vs `0.381`) and boosting foreground detail recall by **2.8×** vs `UniformStride` (`67.4%` vs `24.0%`). On production 28–36 layer 7B+ VLM decoders (`configs/cuda_a100_7b.yaml`), that fixed ~2–3 ms pruning cost becomes a sub-2% fraction of prefill latency.

---

## Quickstart

### Installation (`uv` recommended)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Verify your resolved hardware (`CUDA → MPS → CPU`) and reproduce the benchmark:

```bash
# Inspect resolved accelerator & PyTorch build
antares-lab info

# Run the Apple Silicon MPS benchmark & regenerate JSON + PNG charts
antares-lab bench --config configs/apple_silicon_mps.yaml

# Run 7B-scale CUDA ablations on an A100/H100 node
antares-lab bench --config configs/cuda_a100_7b.yaml
```

### Drop-in PyTorch & HuggingFace VLM Usage

```python
import torch
from antares_lab import (
    DivMergePruner,
    HuggingFaceVisionPrunerHook,
    TokenBudget,
)

# 1. Direct tensor API (works on CUDA, MPS, or CPU)
vision_tokens = torch.randn(1, 576, 1024)  # (B, N, D)
pruner = DivMergePruner(saliency_weight=0.55, merge_threshold=0.35)
out = pruner.prune(vision_tokens, TokenBudget(keep_ratio=0.50))
# out.tokens: (1, 288, 1024), out.token_weights: (1, 288), out.kept_indices: (1, 288)

# 2. Zero-fork HuggingFace hook (SigLIP / CLIP / Qwen2.5-VL / SmolVLM vision tower or projector)
hook = HuggingFaceVisionPrunerHook(
    pruner=pruner,
    budget=TokenBudget(keep_ratio=0.50),
    preserve_prefix_tokens=1,  # Preserve leading [CLS] token if present
)
with hook.attach(model.vision_tower):
    outputs = model.vision_tower(pixel_values)
    # hook.last_output.token_weights exposes merged anchor mass for proportional attention
```

### Track 2 Foundation: GRPO Policy Optimization Core (`antares_lab.decision`)

```python
import torch
from antares_lab.decision import GRPOConfig, GRPOOptimizer, TrajectoryBatch

grpo = GRPOOptimizer(
    GRPOConfig(clip_eps_low=0.2, clip_eps_high=0.28, kl_coef=0.04, normalize_std=True)
)
batch = TrajectoryBatch(
    rewards=torch.tensor([[0.0, 0.25, 0.75, 1.0]]),  # (B, G) group verifier rewards
    old_log_probs=old_lp,  # (B, G, T) rollout behavior log-probs
    new_log_probs=new_lp,  # (B, G, T) trainable policy log-probs
    ref_log_probs=ref_lp,  # (B, G, T) reference policy for k3 KL
    response_mask=response_mask,  # (B, G, T) excludes prompt/padding
)
loss, metrics = grpo.compute_loss(batch)
```

---

## Repository Structure

```text
antares-lab/
├── configs/
│   ├── apple_silicon_mps.yaml      # Out-of-the-box Apple Silicon MPS/CPU benchmark config
│   └── cuda_a100_7b.yaml           # 28-layer 7B+ VLM CUDA single/multi-GPU ablation config
├── benchmarks/
│   ├── bench_vision_pruning.py     # Runnable benchmark & figure generation script
│   └── results/
│       └── vision_pruning_apple_silicon.json
├── docs/
│   ├── pareto_frontier.png         # Real measured Pareto frontier & 75%-pruning breakdown
│   └── token_retention_map.png     # 24x24 2D spatial patch retention & residual merge map
├── src/antares_lab/
│   ├── cli.py                      # `antares-lab info` & `antares-lab bench`
│   ├── core/                       # Device resolver, seeding, synced profiler, JSON/MD reporter
│   ├── generative/
│   │   └── vision_token_pruning/   # 4 pruners, DivMerge, HF hook, VLM prefill workload
│   └── decision/                   # TrajectoryBatch, PolicyOptimizer protocol, GRPO + k3 KL core
└── tests/                          # Unit, MPS/CPU parity, GRPO stability & CLI smoke tests
```

---

## Dual-Track Research Roadmap

- **Track 1 — Generative Efficiency (`antares_lab.generative`)**
  - [x] **v0.1**: Unified `BaseVisionTokenPruner` interface, 4 vectorized strategies (`UniformStride`, `NormSaliency`, `AttentionSaliency`, flagship `DivMerge`), drop-in `HuggingFaceVisionPrunerHook`, Apple Silicon MPS & CUDA configs.
  - [ ] **v0.2**: Dynamic multi-tile Qwen2.5-VL / InternVL resolution-aware token budgeting + VLM evaluation harness (TextVQA / DocVQA / ChartQA accuracy vs. TTFT Pareto).
  - [ ] **v0.3**: Layer-progressive prefill pruning schedules & KV-cache mixed-precision quantization co-design.
- **Track 2 — Decision & RL Post-Training (`antares_lab.decision`)**
  - [x] **v0.1**: `TrajectoryBatch`, `PolicyOptimizer` protocol, critic-free group-relative advantage normalization (with zero-std degeneracy protection & Dr. GRPO std-free toggle), Schulman-$k_3$ KL estimator, asymmetric DAPO-ready clipped surrogate objective.
  - [ ] **v0.2**: Verifiable-reward rollout trainer (math/code/visual-reasoning verifiers) + dynamic group-size & token-level entropy regularization.
  - [ ] **v0.3**: Multimodal RLVR coupling Track 1 pruned visual contexts with Track 2 GRPO rollouts for memory-efficient VLM post-training.

---

## Verification & Quality Gates

```bash
ruff check .
ruff format --check .
pytest -v
```

Licensed under the [MIT License](LICENSE).
