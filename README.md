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

**Antares Lab (`v0.2`)** is a structured, hardware-portable research codebase exploring inference efficiency, RL post-training, and agentic generative recommendation across three interconnected tracks:

| Track | Module | Status | Research Focus & Verified Highlights |
| :--- | :--- | :---: | :--- |
| **Core** | `antares_lab.core` | Verified | `CUDA → MPS → CPU` device resolver, deterministic seeding, synchronized wall-clock & accelerator memory profiler, JSON/Markdown reporters |
| **Track 1 · Generative Efficiency** | `antares_lab.generative.vision_token_pruning` | **v0.1** | Training-free VLM vision token pruning & **`DivMerge`** (MMR diversity + weighted cosine residual merging) + drop-in HuggingFace hook (**3.01× E2E speedup, −75% KV, 0.997 query cos**) |
| **Track 1 · KV Compression** | `antares_lab.generative.kv_quant` | **v0.2 NEW** | **`Sink-KIVI`** asymmetric 2/4/8-bit bit-packed KV-cache quantization (per-channel Key + per-token Value + FP16 sink/recent protection) & **`DivMerge × Sink-KIVI`** co-design (**12.56× KV at 0.9991 cos**, up to **20.21× KV**) |
| **Track 2 · Decision & RL** | `antares_lab.decision` | **v0.1** | Typed `TrajectoryBatch` / `PolicyOptimizer` contracts and critic-free **`GRPOOptimizer`** (group-relative advantages, Dr. GRPO toggle, Schulman-$k_3$ KL, DAPO asymmetric Clip-Higher) |
| **Track 3 · Unified Rec-Agent** | `antares_lab.rec_agent` | **v0.2 NEW** | **End-to-End Generative Recommendation Agent** unifying Track 1 & Track 2: multi-level **RQ-VAE Semantic IDs** + dynamic bitmask **Prefix-Trie** decoding + multi-turn **Memory/Tools/Reflection** + direct **`GRPOOptimizer`** RL post-training (**+75% NDCG@10 over SFT+Trie, 100% compliance, 81% cold-start recall**) + [Architecture Blueprint RFC](docs/architecture/generative-rec-agent.md) |

Everything runs out-of-the-box on **local PyTorch backends (`MPS` / `CPU`)** and scales directly to **NVIDIA CUDA (`A100` / `H100`)** via declarative YAML configs.

---

## 1. End-to-End Generative Recommendation Agent (`antares_lab.rec_agent`) — v0.2

> Full industrial system design, P99 ≤ 80 ms serving latency budget, 10M+ SKU Trie scaling & GRPO reward-hacking playbook: **[Architecture Blueprint RFC (English)](docs/architecture/generative-rec-agent.md)** | **[架构蓝图 RFC (简体中文)](docs/architecture/generative-rec-agent.zh-CN.md)**

Inspired by 2025–2026 unified generative recommenders (OneRec-V2 / OneRec-Think / SIDReasoner / Evo-Rec), `antares_lab.rec_agent` replaces fragmented multi-stage retrieve-and-rank funnels with a four-stage end-to-end agentic pipeline:

1. **Multi-Level RQ-VAE Semantic ID Tokenizer (`rq_vae.py`)**: Compresses dense item embeddings into hierarchical discrete Semantic IDs `(c0, c1, c2, d)` using K-Means++ initialization, EMA codebook updates, **Dead-Code Revival** (100% codebook utilization across all 3 levels), and deterministic collision disambiguation.
2. **Dynamic Bitmask Prefix-Trie Decoding (`trie.py`)**: Enforces 100% valid catalog generation (`Valid-SID = 1.000`) while dynamically pruning out-of-stock, over-budget, already-seen, and explicitly disliked items inside autoregressive beam search and GRPO group rollouts.
3. **Verifiable Multi-Objective GRPO Post-Training (`trainer.py` + `rewards.py`)**: Directly invokes **`antares_lab.decision.GRPOOptimizer`** over constrained group rollouts (`G=8`, DAPO Clip-Higher `0.20/0.28`, Schulman-$k_3$ KL) to align the causal Transformer policy (`GenerativeRecTransformer`) on relevance, semantic cluster proximity, constraint compliance, cold-start discovery, and diversity.
4. **Stateful Agentic Serving & Reflection (`agent.py`)**: Combines `UserPreferenceMemory`, structured `<THINK>` `IntentPlanner`, inspectable catalog tools (`filter_eligible_catalog`, `cold_start_semantic_bridge`, `audit_recommendations`), and a bounded single-pass self-reflection guard (`max_reflections=1`).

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

## 2. Sink-Aware Asymmetric KV-Cache Quantization & `DivMerge` Co-Design (`antares_lab.generative.kv_quant`) — v0.2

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

## 3. Training-Free VLM Vision Token Pruning & `DivMerge` (`antares_lab.generative.vision_token_pruning`) — v0.1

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

### Reproduce All Three Benchmarks via CLI

```bash
# Inspect resolved accelerator (CUDA -> MPS -> CPU)
antares-lab info

# 1. VLM Vision Token Pruning & DivMerge Pareto + 2D Map
antares-lab bench --config configs/local_mps.yaml

# 2. Sink-Aware KV-Cache Quantization & DivMerge x Sink-KIVI Co-Design
antares-lab bench-kv --config configs/kv_quant_local.yaml

# 3. End-to-End Generative Recommendation Agent (RQ-VAE -> SFT -> GRPO -> Agent)
antares-lab bench-rec --config configs/rec_agent_local.yaml

# Scale to CUDA A100/H100 clusters
antares-lab bench --config configs/cuda_a100_7b.yaml
antares-lab bench-rec --config configs/rec_agent_cuda.yaml
```

### Composable PyTorch API Snippets

```python
import torch
from antares_lab import (
    DivMergePruner,
    HuggingFaceVisionPrunerHook,
    QuantizedKVCache,
    TokenBudget,
    build_kv_quantizer,
)

# 1. Vision Token Pruning + Drop-in HuggingFace Hook
pruner = DivMergePruner(saliency_weight=0.55, merge_threshold=0.35)
hook = HuggingFaceVisionPrunerHook(
    pruner=pruner, budget=TokenBudget(keep_ratio=0.50), preserve_prefix_tokens=1
)
with hook.attach(model.vision_tower):
    visual_out = model.vision_tower(pixel_values)

# 2. Sink-Aware 4-bit Asymmetric KV-Cache Quantization (bit-packed uint8 storage)
cache = QuantizedKVCache(build_kv_quantizer("sink_kivi_int4"))
cache.prefill(k_prefill, v_prefill)  # Preserves attention sinks + recent window in FP16
cache.append(k_step, v_step)  # Flushes full groups into packed uint8 storage
```

```python
from antares_lab.rec_agent import (
    AmazonReviewsAdapter,
    GenerativeRecAgent,
    MovieLensAdapter,
    StructuredRecBenchmark,
)

# Run offline deterministic benchmark or plug in local MovieLens / Amazon Reviews files:
split = StructuredRecBenchmark().build()
# split = MovieLensAdapter("/path/to/ml-1m").load()
# split = AmazonReviewsAdapter("/path/to/reviews.jsonl", "/path/to/meta.jsonl").load()
```

---

## Repository Structure

```text
antares-lab/
├── configs/
│   ├── local_mps.yaml              # Vision token pruning local MPS/CPU benchmark
│   ├── cuda_a100_7b.yaml           # 7B+ VLM CUDA ablation config
│   ├── kv_quant_local.yaml         # Sink-KIVI & DivMerge co-design benchmark
│   ├── rec_agent_local.yaml        # Local 3-stage RQ-VAE + SFT + GRPO Rec-Agent
│   └── rec_agent_cuda.yaml         # Large-scale CUDA Rec-Agent training config
├── benchmarks/
│   ├── bench_vision_pruning.py
│   ├── bench_kv_quant.py
│   ├── bench_rec_agent.py
│   └── results/                    # Real verified JSON outputs for all 3 suites
├── docs/
│   ├── pareto_frontier.png         # DivMerge speedup-fidelity Pareto chart
│   ├── token_retention_map.png     # 24x24 spatial patch retention & merge map
│   ├── kv_quant_codesign.png       # Sink-KIVI ablation & 20.2x co-design frontier
│   ├── rec_agent_ablation.png      # GRPO learning curve & 5-system Rec-Agent ablation
│   └── architecture/
│       ├── generative-rec-agent.md       # Industrial Architecture Blueprint RFC (EN)
│       └── generative-rec-agent.zh-CN.md # 端到端生成式推荐智能体架构蓝图 RFC (ZH)
├── src/antares_lab/
│   ├── cli.py                      # `info`, `bench`, `bench-kv`, `bench-rec`
│   ├── core/                       # Device resolver, seeding, synced profiler, reporters
│   ├── decision/                   # TrajectoryBatch, PolicyOptimizer, GRPOOptimizer + k3 KL
│   ├── generative/
│   │   ├── vision_token_pruning/   # 4 pruners, DivMerge, HF hook, prefill stack
│   │   └── kv_quant/               # Real bit-packed Sink-KIVI quantizer & GQA cache
│   └── rec_agent/                  # RQ-VAE, dynamic Prefix-Trie, Transformer, GRPO trainer, Agent, adapters
└── tests/                          # 100+ unit, MPS/CPU parity, bit-pack, GRPO & CLI smoke tests
```

---

## Research Roadmap

- **Track 1 — Generative Efficiency (`antares_lab.generative`)**
  - [x] **v0.1**: `DivMerge` training-free VLM vision token pruning & residual merging + `HuggingFaceVisionPrunerHook`.
  - [x] **v0.2**: `Sink-KIVI` real bit-packed 2/4/8-bit asymmetric KV-cache quantization + `DivMerge × Sink-KIVI` co-design frontier.
  - [ ] **v0.3**: Native Sparse Attention (NSA-style compressed/selected/sliding branches) for ultra-long user behavior & multimodal contexts + TextVQA/DocVQA end-to-end eval harness.
- **Track 2 & Track 3 — Decision RL & Generative Recommendation Agent (`antares_lab.decision`, `antares_lab.rec_agent`)**
  - [x] **v0.1**: Critic-free `GRPOOptimizer` (group-relative advantages, Dr. GRPO, Schulman-$k_3$ KL, DAPO Clip-Higher).
  - [x] **v0.2**: End-to-End Generative Recommendation Agent (`RQVAE` + Dynamic `SemanticIDTrie` + `GenerativeRecTransformer` + direct `GRPOOptimizer` post-training + `UserPreferenceMemory`/Tools/Reflection + bilingual Architecture RFC + MovieLens/Amazon adapters).
  - [ ] **v0.3**: End-to-end joint tokenizer–policy co-training (ETEGRec-style) + Sink-KIVI quantized KV serving for 10K+ long-horizon user interaction histories.

---

## Verification & Quality Gates

```bash
ruff check .
ruff format --check .
pytest -v -W error
```

Licensed under the [MIT License](LICENSE).
