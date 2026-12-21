# Architecture Blueprint RFC: End-to-End Generative Recommendation Agent (`rec_agent`)

**Status**: Implemented & Benchmarked (`v0.4.0` · `antares_lab.rec_agent`)  
**Paradigm**: OneRec-V2 / OneRec-Think / ETEGRec / KDD-2026 STATIC-style Unified Generative Recommendation + Compressed CSR/Bitset Prefix-Trie + Long-History `Sink-KIVI` Serving + GRPO RL Post-Training + Agentic Tool-Use & Reflection  
**Execution Targets**: CUDA / MPS / CPU (`PyTorch >= 2.2`)

---

## 1. Executive Summary

Traditional multi-stage industrial recommendation funnels (Recall → Pre-Rank → Rank → Re-Rank) suffer from three structural bottlenecks:
1. **Objective Fragmentation**: Each stage optimizes a disjoint proxy loss, causing severe exposure bias and ranking-vs-business-constraint mismatch.
2. **Cold-Start Starvation**: ID-embedding models and item-to-item co-visitation tables assign zero or noisy scores to newly onboarded items with no historical clicks.
3. **Hard Constraint Leakage**: Soft penalty terms inside neural rankers cannot guarantee zero out-of-stock, over-budget, already-seen, or explicitly disliked recommendations at serving time.

`antares_lab.rec_agent` unifies retrieval, reasoning, constraint enforcement, cold-start onboarding, and multi-objective RL alignment inside a single end-to-end **Generative Recommendation Agent**:
- **Offline Multimodal Semantic Tokenization (`rq_vae.py`)**: Compresses dense item content embeddings into hierarchical discrete **Semantic IDs (SIDs)** via a multi-level Residual-Quantized VAE (`RQVAE`) with K-Means++ warm-start, EMA codebook updates, dead-code revival, and deterministic collision disambiguation (`SemanticIDIndex`).
- **Dual-Stage Policy Learning (`model.py` + `trainer.py` + `rewards.py`)**: Trains a compact causal Transformer (`GenerativeRecTransformer`) via supervised next-SID pre-training (SFT) over unified history + `<THINK>` control tokens, then aligns the policy directly with **`antares_lab.decision.GRPOOptimizer`** and verifiable multi-objective rewards (relevance + semantic cluster partial credit + hard constraint compliance + cold-start bonus + within-group diversity) anchored by unbiased Schulman-$k_3$ KL divergence.
- **Online Agentic Serving (`agent.py` + `trie.py`)**: Orchestrates `UserPreferenceMemory` → `IntentPlanner (<THINK>)` → `CatalogToolRegistry` (`filter_eligible_catalog` + `cold_start_semantic_bridge`) → **Dynamic Prefix-Trie Constrained Decoding** (`SemanticIDTrie` with $O(1)$ subtree bitmask pruning) → `audit_recommendations` + bounded single-pass self-reflection (`max_reflections=1`).

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline Indexing & Representation Pipeline"]
        EMB["Multimodal Item Content Embeddings (N x D)"]
        RQVAE["Multi-Level RQ-VAE (K-Means++ + EMA + Dead-Code Revival)"]
        SIDX["SemanticIDIndex (Unique Bijective SIDs + Prefix Map)"]
        TRIE["SemanticIDTrie (Level-Offset Prefix Trie + Subtree Bitmasks)"]
        EMB --> RQVAE --> SIDX --> TRIE
    end

    subgraph Training["Dual-Stage Training Pipeline (SFT -> GRPO)"]
        LOGS["Historical Interaction Sessions (Warm Logs)"]
        SFT["Stage 2: Supervised Next-SID Pre-Training (GenerativeRecTransformer)"]
        REF["Frozen SFT Reference Policy (pi_ref)"]
        ROLL["Constrained Group Rollout (G Valid SIDs / Prompt)"]
        VER["Verifiable Multi-Objective Rewards (Relevance + Constraints + Cold-Start + Diversity)"]
        GRPO["Stage 3: antares_lab.decision.GRPOOptimizer (Clip-Higher + Schulman-k3 KL)"]
        LOGS --> SFT
        SIDX --> SFT
        SFT --> REF
        SFT --> ROLL
        TRIE --> ROLL
        ROLL --> VER --> GRPO
        REF --> GRPO
        GRPO -->|"Policy Update (pi_theta)"| ROLL
    end

    subgraph Online["Online Low-Latency Agentic Serving (P99 <= 80 ms Target)"]
        REQ["User Request + Live Context"]
        MEM["1. UserPreferenceMemory (Recency-Weighted Profile & Dislikes)"]
        PLAN["2. IntentPlanner (Emit <THINK> Tokens & Diversity Targets)"]
        T1["3a. Tool: filter_eligible_catalog (Stock / Budget / Dislikes / Dedup -> Bitmask)"]
        T2["3b. Tool: cold_start_semantic_bridge (RQ-VAE Prefix Lookup for Fresh Items)"]
        DEC["4. Dynamic Prefix-Trie Constrained Beam Decode (GRPO Policy + Live Mask)"]
        AUD["5. Tool: audit_recommendations (Hard Violations / Collapse / Cold-Start Check)"]
        REFL["Bounded Self-Reflection Pass (max_reflections=1, Diversified Trie Re-Decode)"]
        RESP["Structured RecommendationTrace + Top-K Slate"]

        REQ --> MEM --> PLAN
        PLAN --> T1
        PLAN --> T2
        T1 -->|"Dynamic Allowed Mask"| DEC
        T2 -->|"Semantic Prefix Boost & Cold Frontier"| DEC
        GRPO -.->|"Deployed Checkpoint"| DEC
        TRIE -.-> DEC
        DEC --> AUD
        AUD -->|"Passed"| RESP
        AUD -->|"Issue Detected (<= 1 pass)"| REFL --> RESP
    end
```

### 2.1 Core Module Contracts

| Module | Primary Types & Entrypoints | Responsibility |
| :--- | :--- | :--- |
| `rec_agent/rq_vae.py` | `RQVAE`, `ResidualQuantizerLayer`, `SemanticIDIndex`, `SemanticIDDiagnostics` | Multi-level residual quantization, K-Means++ init, EMA & dead-code revival, unique bijective SID assignment `(c0, c1, c2, d)`, prefix-to-item lookup, incremental cold-start onboarding (`register_new_item`). |
| `rec_agent/trie.py` | `RecVocab`, `SemanticIDTrie`, `SemanticTrieProtocol`, `TrieConstrainedLogitsProcessor`, `constrained_beam_search`, `sample_constrained_group` | Disjoint-offset SID vocabulary, reference prefix trie with $O(1)$ subtree bitmask pruning, protocol shared with the compressed CSR trie, vectorized `-inf` logits masking, constrained/unconstrained beam decoding, batched GRPO group rollouts. |
| `rec_agent/compressed_trie.py` | `CompressedSemanticIDTrie`, `CatalogBitset`, `CompressedTrieStats`, `estimate_pointer_trie_bytes` | **v0.4**: Vectorized `np.lexsort` CSR + hybrid dense top-level lookup + 3-level hierarchical `uint64` `CatalogBitset` enabling million-scale SIDs (`25.69 MiB` for 1M items) and $O(1)$ zero-rebuild live OOS/budget pruning. |
| `rec_agent/etegrec.py` | `ETEGRecJointTrainer`, `JointAlignmentLoss`, `ETEGRecConfig`, `ETEGRecTrainConfig`, `ETEGRecRoundLog`, `build_capacity_bounded_sid_index` | **v0.4**: End-to-end tokenizer–policy alignment ($\mathcal{L}_{\text{SIA}}$ symmetric sequence-item KL + $\mathcal{L}_{\text{PSA}}$ preference-semantic InfoNCE + codebook balance/dead-code revival) supporting alternating and joint schedules. |
| `rec_agent/kv_serving.py` | `RecTransformerKVCache`, `prefill_rec_kv_cache`, `kv_cached_decode_step`, `kv_cached_constrained_beam_search`, `resolve_rec_quantizer` | **v0.4**: Direct `rec_agent × Sink-KIVI` serving engine aligning `<BOS>` sinks + quantized lifetime behavior history + FP16 recent session & `<THINK>` plan with prefix-shared constrained beam search. |
| `rec_agent/scale_benchmark.py` | `run_rec_agent_scale_benchmark`, `RecAgentScaleReport`, `render_rec_agent_scale_chart` | **v0.4**: Reproducible 3-suite scale co-design benchmark (Suite A 1K→1M CSR Trie, Suite B long-history `Sink-KIVI` latency & fidelity, Suite C ETEGRec alternating vs. decoupled vs. joint ablation). |
| `rec_agent/model.py` | `GenerativeRecTransformer`, `RecModelConfig`, `build_session_prompt` | Compact RMSNorm + Causal Self-Attention + SwiGLU decoder operating over history SIDs + `<THINK>` tokens; exposes `compute_sft_loss` and `evaluate_sequence_log_probs`. |
| `rec_agent/datasets.py` | `StructuredRecBenchmark`, `MovieLensAdapter`, `AmazonReviewsAdapter`, `RecDatasetSplit` | Deterministic offline benchmark (512 items, 20% cold-start holdout, 16% stockouts, sequential drift, budget & dislike constraints) plus zero-network local file adapters for MovieLens and Amazon Reviews. |
| `rec_agent/rewards.py` | `RecRewardConfig`, `compute_rec_trajectory_rewards`, `ndcg_at_k`, `constraint_compliance_rate`, `cold_start_recall_at_k` | Verifiable multi-objective GRPO trajectory reward functions and six-axis offline evaluation metrics. |
| `rec_agent/trainer.py` | `train_rq_vae`, `train_sft`, `train_grpo`, `GRPOStepLog` | Orchestrates Stage 1 (RQ-VAE) → Stage 2 (SFT with best-val checkpointing) → Stage 3 (`antares_lab.decision.GRPOOptimizer` + `TrajectoryBatch` optimization). |
| `rec_agent/agent.py` | `GenerativeRecAgent`, `UserPreferenceMemory`, `IntentPlanner`, `CatalogToolRegistry`, `RecommendationTrace` | Stateful multi-turn user memory, structured `<THINK>` planning, 3 inspectable catalog tools, dynamic constrained decoding, and bounded self-reflection with per-stage timing telemetry. |

---

## 3. Verified Local Ablation Benchmark

All metrics below are **real measured outputs** (`benchmarks/results/rec_agent_local.json`, `docs/rec_agent_ablation.png`) from running `python benchmarks/bench_rec_agent.py --config configs/rec_agent_local.yaml` on PyTorch MPS Backend (`seed=42`, 512 catalog items, 96 held-out cold-start items, 1,800 train / 160 val / 220 test sessions, total end-to-end training + evaluation runtime `29.03s`):

- **Stage 1 RQ-VAE Diagnostics**: `512/512` unique bijective SIDs, **100.0%** codebook utilization across all 3 levels (`[1.0, 1.0, 1.0]`), `27` dead codes revived during training, `12.3%` raw prefix collision rate cleanly resolved via deterministic disambiguation suffix, final reconstruction MSE `0.00498`.
- **Stage 3 GRPO RL Curve (`GRPOOptimizer`)**: Over 48 steps (`G=8`, `B=32`, asymmetric Clip-Higher `0.20/0.28`, Schulman-$k_3$ KL $\beta=0.035$), mean batch reward rose from `0.9262 → 1.5846` (EMA `0.93 → 1.46`, `+0.54`), validation `NDCG@10` rose from `0.3128 → 0.3967` (`+0.0839` / `+26.8%` relative), and rollout constraint compliance rose from `52.3% → 84.0%`.

| System | NDCG@10 | Recall@10 | Valid-SID | Compliance | Cold-Start R@10 | Diversity | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Popularity + Co-Vis | 0.3502 | 0.2500 | 1.0000 | 0.5968 | 0.0000 | 0.4969 | 0.15 |
| SFT (Unconstrained) | 0.2721 | 0.2117 | 0.9259 | 0.4909 | 0.0023 | 0.1901 | 7.78 |
| SFT + Prefix-Trie | 0.2835 | 0.2212 | 1.0000 | 0.5155 | 0.0064 | 0.2004 | 12.14 |
| SFT + Trie + GRPO | 0.3704 | 0.2674 | 1.0000 | 0.7027 | 0.0962 | 0.2148 | 8.32 |
| **Rec-Agent (Full)** | **0.4963** | **0.3068** | **1.0000** | **1.0000** | **0.8095** | **0.4736** | **22.46** |

![Antares Lab Rec-Agent Ablation Chart](../rec_agent_ablation.png)

**Key Takeaways**:
1. **Prefix-Trie eliminates hallucinations**: Unconstrained SFT hallucinates invalid Semantic IDs on `7.4%` of top-10 slots (`0.9259`), while `SemanticIDTrie` guarantees `1.0000` catalog validity and lifts NDCG@10 (`0.2721 → 0.2835`), Recall@10 (`0.2117 → 0.2212`), and Compliance (`0.4909 → 0.5155`).
2. **GRPO overtakes classical Co-Visitation in weights alone**: Optimizing the SFT checkpoint with `GRPOOptimizer` yields `+30.7%` relative NDCG@10 (`0.2835 → 0.3704`), `+18.7 pp` constraint compliance (`0.5155 → 0.7027`), and `15.0×` cold-start recall (`0.0064 → 0.0962`), surpassing `Popularity + Co-Vis` (`0.3502`) with no extra inference-time architecture.
3. **Full Rec-Agent closes the production gap**: Combining `UserPreferenceMemory`, dynamic runtime constraint masking inside the Trie, RQ-VAE `cold_start_semantic_bridge`, and bounded reflection pushes NDCG@10 to **`0.4963`** (`+41.7%` over Co-Vis, `+34.0%` over GRPO), achieves **`1.0000` hard constraint compliance**, lifts Cold-Start Recall@10 to **`0.8095`**, and restores category diversity from collapsed `0.2148` to **`0.4736`**.

---

## 4. Million-Scale Co-Design Benchmark (`v0.4.0`): CSR/Bitset Trie × Long-History `Sink-KIVI` × ETEGRec

To validate production-scale bottlenecks beyond 512-item pointer tries and short sessions, `v0.4.0` adds three concrete subsystems (`compressed_trie.py`, `kv_serving.py`, `etegrec.py`) and a unified scale co-design benchmark (`antares-lab bench-rec-scale --config configs/rec_agent_scale_local.yaml`, saved to `benchmarks/results/rec_agent_scale_local.json` and `docs/rec_agent_scale_codesign.png`, PyTorch `2.15.0`, `MPS Backend`, `float16`, `seed=42`, total runtime `20.81s`).

![Antares Lab Rec-Agent Scale Co-Design Chart](../rec_agent_scale_codesign.png)

### 4.1 Suite A · Million-Scale Compressed CSR/Bitset Prefix-Trie (`L = 4`, `K = 64`)

Inspired by KDD 2026 STATIC (`arXiv:2602.22647`), `CompressedSemanticIDTrie` replaces Python pointer trees with a vectorized `np.lexsort` CSR array layout, dense level-0/1 lookup tables, and a 3-level hierarchical `uint64` `CatalogBitset` indexed in Trie DFS pre-order so every subtree maps to a contiguous leaf range `[lo_u, hi_u)`:

| Catalog Size (Unique SIDs) | CSR + Bitset (MiB) | Bytes / Item | CSR Build (ms) | 5% Live OOS Toggle (ms) | Mean Query (μs) | Pointer Full / Struct (MiB) | Mem Savings vs. Full / Struct |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1,000 | 0.072 | 75.95 | 0.41 | 0.07 | 9.44 | 1.106 / 0.832 | 15.3× / 11.5× |
| 5,000 | 0.255 | 53.46 | 0.58 | 0.07 | 12.61 | 8.116 / 3.360 | 31.8× / 13.2× |
| 10,000 | 0.455 | 47.70 | 0.79 | 0.09 | 13.59 | 22.545 / 6.066 | **49.6× / 13.3×** (43.8× build) |
| 50,000 | 2.001 | 41.96 | 2.89 | 0.30 | 16.24 | — | — |
| 200,000 | 7.741 | 40.59 | 9.88 | 1.09 | 19.96 | — | — |
| **1,000,000** | **25.689** | **26.94** | **43.50** | **5.61** (50K SKUs) | **22.20** | — | Scales linearly to 10M+ (~260 MiB) |

### 4.2 Suite B · Long-History `rec_agent × Sink-KIVI` Serving (`S = 256 → 2048`, `Beam = 12`, `16L × B = 32`)

`RecTransformerKVCache` maps `Sink-KIVI`'s exact 3-region structure onto recommendation prompts: `<BOS>`/profile anchors (`num_sink_tokens=4`) and the active session + `<THINK>...</THINK><REC>` tokens (`recent_window=32`) stay in FP16, while long historical behavior is bit-packed into `uint8` (`G = 32`, per-channel Keys, per-token Values), followed by single-prefill prefix-shared constrained beam search:

| Method @ `S = 2048` (~408 History Items) | Decode Median / P95 (ms) | Speedup vs. Uncached | 16L × B=32 KV (MiB) | KV Comp. (Eff. Bits) | Logit Cos ↑ | Rel L2 ↓ | Top-10 Overlap ↑ | Valid / Comp. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Uncached Recompute (FP16)` | 125.00 / 190.84 | 1.00× | 511.75 | 1.00× (16.00) | — | — | — | 100% / 100% |
| `FP16 Prefix KV + CSR Trie` | 18.33 / 25.44 | 6.82× | 511.75 | 1.00× (16.00) | 1.00000 | 0.00000 | 100.0% | 100% / 100% |
| `Naive Per-Token 4-bit + CSR` | — | — | 159.92 | 3.20× (5.00) | 0.99999 | 0.00282 | 98.33% | 100% / 100% |
| **`Sink-KIVI 4-bit + CSR (Ours)`** | **21.18 / 26.83** | **5.90×** | **166.18** | **3.08× (5.20)** | **1.00000** | **0.00097** | **98.33%** | **100% / 100%** |
| `Naive Per-Token 2-bit + CSR` | — | — | 95.95 | 5.33× (3.00) | 0.99719 | 0.05607 | 92.50% | 100% / 100% |
| **`Sink-KIVI 2-bit + CSR (Ours)`** | **21.67 / 27.37** | **5.77×** | **103.32** | **4.95× (3.23)** | **0.99996** | **0.00839** | **95.83%** | **100% / 100%** |

> **Fidelity Finding**: At 4-bit, `Sink-KIVI` lowers logit relative L2 error by **2.9×** over naive per-token quantization (`0.00097` vs. `0.00282`). At 2-bit, `Sink-KIVI` cuts relative L2 error by **6.7×** (`0.00839` vs. `0.05607`) and lifts Top-10 beam overlap by **`+3.3 pp`** (`95.83%` vs. `92.50%`) while shrinking served KV cache **4.95×** (`511.8 → 103.3 MiB`).

### 4.3 Suite C · ETEGRec Joint End-to-End Alignment vs. Decoupled SFT (Matched 120 Rec Steps)

Following SIGIR 2025 ETEGRec (`arXiv:2409.05546`), `JointAlignmentLoss` couples the `RQVAE` tokenizer and `GenerativeRecTransformer` via symmetric Sequence-Item Alignment ($\mathcal{L}_{\text{SIA}}$, stop-grad KL) and Preference-Semantic Alignment ($\mathcal{L}_{\text{PSA}}$, InfoNCE), plus codebook balance regularization and dead-code revival. Under strictly matched 120 recommender update steps (`512` items, `1,200` train / `180` test sessions, `5` alternating rounds):

| Training & Serving Regime | NDCG@10 ↑ | Recall@10 ↑ | Cold-Start R@10 ↑ | Valid-SID / Comp. | Codebook Util | SID Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Decoupled (Frozen RQ-VAE)` | 0.3451 | 0.2792 | 0.1829 | 1.0000 / 1.0000 | 87.5% | 0.0% |
| `ETEGRec Alternating` | 0.3489 | 0.2870 | 0.1463 | 1.0000 / 1.0000 | 77.1% | 61.1% |
| `ETEGRec Joint` (Simultaneous) | 0.3173 | 0.2532 | 0.1162 | 1.0000 / 1.0000 | 81.3% | 92.6% |
| **`ETEGRec Alternating + Sink-KIVI 4-bit`** | **0.3497** | **0.2875** | **0.1481** | **1.0000 / 1.0000** | **77.1%** | **61.1%** |

> **Honest Engineering Takeaways**: (1) **Alternating beats simultaneous Joint optimization** (`0.3489` vs. `0.3173` NDCG@10): updating both networks simultaneously creates extreme SID non-stationarity (`92.6%` SID churn vs. `61.1%` alternating), forcing the Transformer to chase moving targets. (2) **Warm-vs-Cold Tradeoff**: Alternating alignment improves overall NDCG@10 (`+0.38 pts`) and Recall@10 (`+0.78 pts`) over frozen RQ-VAE, while slightly pulling codebooks toward warm behavioral clusters (cold-start R@10 `0.1829 → 0.1463`) — confirming why online serving should retain `cold_start_semantic_bridge` + content-anchored regularization. (3) **Zero-Loss Quantized Serving**: Serving the aligned ETEGRec checkpoint through `Sink-KIVI 4-bit` + `CompressedSemanticIDTrie` preserves full accuracy (`0.3497` NDCG@10, `100%` Valid-SID & compliance).

---

## 5. Production Latency Budget (P99 ≤ 80 ms SLA)

The table below pairs our **production P99 ≤ 80 ms serving budget** (targeting 10M+ SKU catalogs with a 1B–3B generative policy served on GPU accelerators) with our **measured local reference latencies** from `benchmarks/results/rec_agent_local.json`:

| Serving Stage | Production Target (P50 / P99) | Local Reference (Median / P95) | Production Optimization Mechanism |
| :--- | :---: | :---: | :--- |
| **1. Session Memory Read** (`UserPreferenceMemory`) | 2 ms / 4 ms | 0.059 ms / 0.069 ms | Redis/Dragonfly hot-ring per-user state + incremental decayed embedding cache. |
| **2. Intent Planning (`<THINK>`)** (`IntentPlanner`) | 4 ms / 8 ms | 0.014 ms / 0.017 ms | Lightweight rule/distilled planner (or speculative 4–8 control tokens fused into prefill). |
| **3. Tool Pre-Filter & Cold-Start Bridge** (`CatalogToolRegistry`) | 3 ms / 6 ms | 4.621 ms / 6.237 ms | Parallel Roaring bitmap intersection (stock $\cap$ budget $\cap$ geo) + pre-indexed RQ-VAE prefix table. |
| **4. KV-Cached Constrained Beam Decode** (`SemanticIDTrie` + Policy) | 18 ms / 35 ms | 7.932 ms / 11.401 ms | Single prefill + 4-step KV-cached decode (`L=4` tokens!) + GPU-resident CSR Trie mask kernel. |
| **5. Audit & Optional Reflection** (`max_reflections=1`) | 2 ms (pass) / 25 ms (reflect) | 6.559 ms / 15.026 ms | Zero-copy slate check (<1 ms when passing); single conditional secondary Trie pass on collapse only. |
| **End-to-End Total** | **~29 ms P50 / ≤ 78 ms P99** | **20.24 ms Median / 31.12 ms P95** | Strict reflection circuit-breaker (`max_reflections=1` + deadline guard at 55 ms). |

---

## 6. Deep Production Engineering Playbook

### 6.1 Preventing RQ-VAE Codebook Collapse & Live Cold-Start Item Onboarding

**Failure Mode**: Naive VQ-VAE / RQ-VAE training suffers severe codebook collapse—especially at deeper residual levels ($l \ge 1$)—where $>70\%$ of centroids receive zero assignments, inflating collision buckets (`max_bucket_size > 100`) and destroying semantic hierarchy.

**Engineering Protocol**:
1. **Sequential Residual K-Means++ Warm-Start**: Before gradient updates begin, initialize level $l=0$ centroids with K-Means++ + Lloyd refinement on encoder outputs $z_e$, subtract quantized vectors $r^{(1)} = z_e - \hat{z}_q^{(0)}$, and repeat sequentially for $l = 1, \dots, L-1$.
2. **EMA Updates + Dead-Code Revival**: Track per-code assignment counts over sliding windows (`usage_count`). Every $E_{\text{rev}}$ epochs, locate codes with usage below threshold $\tau$ and re-seed them from the highest-reconstruction-error residuals plus small isotropic jitter (`1e-2 * std`), resetting their EMA cluster counts cleanly. In our local benchmark, revival rescued 27 underutilized entries and achieved `100.0%` utilization across all 3 levels.
3. **Zero-Retrain Cold-Start Item Onboarding**:
   - When a new SKU arrives at serving time, compute its multimodal content embedding $e_{\text{new}}$ (title + image + structured attributes), project through the frozen `RQVAE.encode_codes(e_new)` to obtain `(c0, c1, c2)`, and allocate the next free disambiguation index `d` via `SemanticIDIndex.register_new_item(...)`.
   - Insert `(c0, c1, c2, d)` atomically into the live `SemanticIDTrie` (`trie.insert_item`) and append the SKU to the cold-start prefix index (`prefix_to_items[(c0, c1)]`).
   - Because `cold_start_semantic_bridge` matches users by continuous RQ-VAE latent proximity + shared `(c0, c1)` prefixes, the brand-new SKU becomes discoverable in **< 100 ms** after ingestion with zero model retraining.
4. **Codebook Versioning & Drift Governance**: Pin `codebook_version` in both the model checkpoint and online Trie service. Perform full codebook re-quantization on a weekly/bi-weekly cadence behind dual-shadow Trie indexes (`v_curr` + `v_next`) so rolling SFT/GRPO deployments never read mismatched token IDs.

---

### 6.2 Scaling Prefix-Trie Constrained Decoding to 10M+ SKUs

`v0.4.0` moves this design from blueprint into verified code via `CompressedSemanticIDTrie` and `CatalogBitset` (`rec_agent/compressed_trie.py`):

1. **Compressed CSR + Hybrid Dense Layout (Verified to 1M SIDs)**:
   - Stores level-0/1 transitions in dense flat tables and deeper levels in contiguous CSR arrays (`row_ptr`, `edge_token`, `child_node`) built via vectorized `np.lexsort`.
   - Measured footprint is **`25.69 MiB` (`26.94 B/item`) at 1M unique 4-level SIDs** (built in `43.5 ms`), projecting linearly to **`~250–270 MiB` at 10M SKUs** — small enough to replicate inside every serving worker's HBM/RAM.
2. **DFS Pre-Order Interval Indexing + 3-Level Hierarchical `uint64` Bitset (Roaring-Ready)**:
   - Re-indexing leaves in Trie DFS pre-order maps every subtree $u$ at any depth to a contiguous interval `[lo_u, hi_u)`.
   - `CatalogBitset` maintains a 3-level `uint64` bitset hierarchy (`L0` leaves → `L1` 64-leaf summary → `L2` 4,096-leaf super-summary), checking `any_in_range(lo_u, hi_u)` in $O(1)$ bit operations with zero bitset copying and toggling **50,000 live OOS items in `5.61 ms`** without rebuilding the Trie. At 10M–100M SKUs, the same DFS-interval interface drops directly onto compressed Roaring Bitmaps.
3. **Hierarchical Shard Routing**:
   - Partition the Trie by top-level coarse prefix `c0` across inference workers only if catalog size exceeds 100M SKUs; for $\le 50\text{M}$ SKUs, full replica + DFS-interval bitsets eliminates network hops inside the beam loop completely.

---

### 6.3 GRPO Reward Hacking Prevention & RL Stability

Applying reinforcement learning directly to generative recommenders exposes well-known failure modes if rewards or clipping are misconfigured:

1. **Popularity & Mode Collapse**:
   - *Symptom*: The policy assigns 95% probability mass to 1–2 universally safe in-stock low-price items, inflating rollout hit rate while collapsing Recall@10 and Diversity.
   - *Mitigation*: Include **within-group duplicate penalties** (`duplicate_in_group_penalty = -0.25`) alongside unique-item bonuses (`diversity_unique_bonus = +0.15`) inside `compute_rec_trajectory_rewards`, plus monitor `policy_entropy` as a hard early-stopping floor.
2. **Unbiased Non-Negative KL Anchoring (Schulman-$k_3$)**:
   - `antares_lab.decision.GRPOOptimizer` uses the exact non-negative $k_3$ estimator:
     $$\hat{D}_{\text{KL}}^{(k_3)}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1 \ge 0$$
   - Pair with an adaptive KL schedule (increase $\beta$ when batch KL exceeds target $\text{KL}_{\max}$, e.g., $2.0$–$2.5$, or apply cosine LR annealing) so the policy retains pretrained semantic structure while shifting mass toward constraint-compliant & cold-start-compatible SIDs.
3. **DAPO-Style Asymmetric Clip-Higher (`clip_eps_low=0.20, clip_eps_high=0.28`)**:
   - Standard symmetric clipping (`0.20 / 0.20`) suppresses probability growth on low-probability exploration items—especially held-out cold-start SIDs whose SFT probability starts near $10^{-4}$. Widening `clip_eps_high` allows positive-advantage exploration tokens to climb faster while preserving tight downward clipping against destructive gradient spikes.
4. **Verifier-First Reward Design**:
   - Ground every reward component in deterministic programmatic verifiers (ground-truth engagement labels, live inventory/budget/dislike rules, exact catalog membership, and cluster hierarchy) rather than an uncalibrated learned reward model, eliminating Goodhart exploitation.

---

### 6.4 Connecting Track 1 (`Sink-KIVI` KV Quantization) to Ultra-Long User History Serving

In real-world platforms (short video, e-commerce, news feeds), users accumulate **$10^4$ to $10^5$ lifetime interaction events** ($40\text{K}$–$400\text{K}$ Semantic ID tokens at $L=4$ tokens/item). `v0.4.0` implements this co-design end-to-end in `rec_agent/kv_serving.py` (`RecTransformerKVCache` + `kv_cached_constrained_beam_search`):

- **Attention Sink + Recent Session Preservation**: Sequential recommendation attention concentrates on (a) `<BOS>` / static user profile anchors (`num_sink_tokens=4`) and (b) the active session + `<THINK>...</THINK><REC>` plan (`recent_window=32..128`), both kept strictly in FP16/BF16.
- **Asymmetric Middle-History Compression (`Sink-KIVI`)**: Older lifetime interactions are quantized per-channel for Keys and per-token for Values into real bit-packed `uint8` INT4/INT2 blocks:
  - **Measured Local Co-Design (`S = 2048`, 16L × B = 32)**: `Sink-KIVI 4-bit + CSR` achieves **`5.90×` decode speedup** (`125.0 → 21.2 ms`) and **`3.08×` KV reduction** (`511.8 → 166.2 MiB`) at `1.0000` logit cosine / `0.00097` Rel L2 / `98.3%` Top-10 beam overlap; `Sink-KIVI 2-bit + CSR` reaches **`4.95×` KV reduction** (`103.3 MiB`) with **6.7× lower error** than naive 2-bit.
  - **Hierarchical Prefill Caching & GPU Scaling**: Persist quantized historical KV pages per `user_id` across requests (`prefix_kv_cache`) so each request only prefills the latest clicks + `<THINK>` plan + 4-step constrained SID decode. For 5M-item CSR Trie and `S = 4096` 24-layer GPU runs, see `configs/rec_agent_scale_cuda.yaml` and `benchmarks/cloud_gpu/run_rec_agent_scale_h100.sh`.

---

### 6.5 Online A/B Evaluation & Production Safety Guardrails

Before promoting any `rec_agent` checkpoint from offline replay to live traffic:

1. **Experiment Design**:
   - Run **user-level randomized A/B buckets** (never request-level randomization, which contaminates `UserPreferenceMemory` and cross-turn reflection!) preceded by a 1% shadow/dark-launch validation phase to verify latency and constraint invariants.
2. **North-Star Metrics vs. Non-Negotiable Guardrails**:
   - *North-Star*: Long-term Session Retention / Next-Day Return Rate, Conversion-Weighted GMV / Watch-Time, Cold-Start 7-Day Graduation Rate (fraction of new items reaching healthy exposure).
   - *Hard Guardrails (Automated Canary Rollback Triggers)*:
     - **Hard Constraint Violation Rate** (OOS / Over-Budget / Disliked / Blocked): MUST remain **strictly `0.00%`** (any non-zero violation triggers immediate fallback to static filtered Trie).
     - **Valid-SID Rate**: MUST remain **`100.0%`**.
     - **Serving Latency SLA**: P99 end-to-end latency $\le 80\text{ ms}$; if P99 exceeds 70 ms for 3 consecutive minutes, automatically disable conditional reflection (`max_reflections=0`) as a graceful load-shedding circuit breaker.
     - **Category Concentration Guardrail**: Mean slate normalized category entropy drop $> 10\%$ vs. control or single-category dominance $> 60\%$ halts rollout and triggers `IntentPlanner` cap review.
     - **Cold-Start Impression Floor**: Ensure cold-start impressions stay within configured exploration budget (e.g., 10%–25% of slots) to protect short-term CTR while maximizing catalog freshness.
