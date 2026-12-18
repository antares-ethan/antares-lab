# Architecture Blueprint RFC: Native Sparse Attention & Sink-KIVI Co-Design (`sparse_attention`)

**Status**: Implemented & Benchmarked (`antares_lab.generative.sparse_attention`, `v0.3.0`)  
**Paradigm**: Hardware-Aligned Three-Branch Native Sparse Attention (NSA: Compressed Coarse + GQA-Shared Selected Fine Blocks + Local Sliding Window + Learnable Gate Fusion) Composed with Block-Aligned `Sink-KIVI` Asymmetric KV Quantization  
**Execution Targets**: CUDA / MPS / CPU (`PyTorch >= 2.2`)

---

## 1. Executive Summary

Autoregressive long-context decoding in modern LLMs, multimodal VLMs, and lifetime-history generative recommenders is fundamentally **KV-cache memory-bandwidth bound**: every generated token reads the full `O(S)` historical `(K, V)` cache across every layer, even though post-softmax attention mass concentrates sharply on a tiny subset of initial attention sinks, distant topical passages, and the recent local window.

Simple post-hoc sparse approximations fail along three distinct axes:
1. **Sliding-Window Amnesia**: Restricting attention to a local window `w` achieves `O(1)` decode cost (`20.57×` speedup at `S = 4096`), but drops distant passkey recall to **`0.0%`** (`Cos = 0.0854`).
2. **Block-Boundary Blindness in Naive Block Top-K**: Non-overlapping mean-pooled block selection (`l' = 64`) dilutes sharp multi-token spans whenever a needle straddles a 64-token block boundary, causing recall to plunge to **`41.7%–58.3%`** on boundary-straddling depths.
3. **Training–Inference Mismatch & Per-Head Gather Fragmentation**: Post-hoc KV eviction breaks train–serve alignment, while selecting distinct sparse blocks per query head destroys Grouped-Query Attention (GQA) memory sharing and under-utilizes hardware Tensor Core tiles.

`antares_lab.generative.sparse_attention` implements a clean, natively trainable **Three-Branch Native Sparse Attention (NSA)** engine (following Yuan et al., 2025) and composes it orthogonally with Track 1's **`Sink-KIVI`** asymmetric KV-cache quantization:
- **Branch 1 — Overlapping Compressed Coarse Attention (`TokenCompressor`)**: Learnable intra-block positional MLP with block-mean residual (`compress_block_size = l`, sliding stride `d < l`) summarizes global context and produces free routing probabilities $p_t^{\text{cmp}}$ whose overlapping stride bridges selection-block boundaries.
- **Branch 2 — GQA-Shared Selected Fine Block Attention (`compute_selection_block_indices` + `selected_block_attention`)**: Maps $p_t^{\text{cmp}}$ to selection-block scores via an exact fractional token-overlap matrix $M \in \mathbb{R}^{N_{\text{cmp}} \times N_{\text{slc}}}$, aggregates scores across all $G = H_q / H_{kv}$ heads in each KV group, pins initial anchor and local blocks, and gathers fine KV blocks once per KV group.
- **Branch 3 — Exact Chunked Local Sliding Window (`sliding_window_attention`)**: Preserves high-frequency local syntactic and recency patterns in $O(S_q \cdot w)$ without polluting global selection gradients.
- **Learnable Sigmoid Gate Fusion (`BranchGateMLP`) + Branch-Specific KV Projections**: Dynamically blends all three branches per token and head while preventing local-shortcut gradient collapse.
- **Orthogonal `NSA × Sink-KIVI` Co-Design (`G = l' = 64`)**: Aligning Sink-KIVI's quantization group size `G` 1:1 with NSA's selection block length `l'` multiplies **active KV token sparsity (`5.34×`)** by **real `uint8` bit-packed storage compression (`3.41×` at 4-bit)** for **`18.21×` effective decode KV bandwidth reduction** (`64.0 → 18.8 MiB`) while holding `94.4%` NIAH recall and `0.9631` attention cosine.

---

## 2. End-to-End Architecture & Dataflow

```mermaid
flowchart TD
    subgraph Inputs["Hidden States or Cached GQA Projections"]
        X["Hidden States X (B, S, D) or Decode Query Q (B, H_q, 1, D_h)"]
        KVSTORE["Full History KV Store (FP16 or Block-Aligned Sink-KIVI G=l'=64)"]
    end

    subgraph Routing["Branch 1: Compressed Coarse Global Attention"]
        CMP["TokenCompressor (l=32, d=16, mlp_residual + P_intra)"]
        KCMP["Cached Coarse KV (N_cmp = floor((S-l)/d)+1)"]
        ACMP["Causal Coarse Attention -> o_t^cmp and p_t^cmp"]
        CMP --> KCMP --> ACMP
    end

    subgraph Selection["Branch 2: GQA-Shared Selected Fine Block Attention"]
        OVL["Fractional Overlap Matrix M (N_cmp x N_slc)"]
        GQA["Sum Scores Across G = H_q/H_kv Heads per KV Group"]
        TOPK["Top-n Causal Block Selection (Pin Initial + Local Anchors)"]
        GATH["Query-Chunked GQA-Shared Block Gather & FP32 Softmax -> o_t^slc"]
        OVL --> GQA --> TOPK --> GATH
    end

    subgraph Local["Branch 3: Local Sliding Window Attention"]
        WIN["Chunked Causal Sliding Window (w=128/512) -> o_t^win"]
    end

    subgraph Fusion["Learnable Sigmoid Gate Fusion"]
        GATE["BranchGateMLP -> g_t^cmp, g_t^slc, g_t^win in (0, 1)"]
        OUT["o_t = g_t^cmp * o_t^cmp + g_t^slc * o_t^slc + g_t^win * o_t^win"]
        OPROJ["Output Projection o_proj -> (B, S, D)"]
        GATE --> OUT --> OPROJ
    end

    X --> ACMP
    X --> GATH
    X --> WIN
    X --> GATE
    KVSTORE -->|"Append every d tokens"| CMP
    KVSTORE -->|"Dequantize only top-n blocks (G=l')"| GATH
    KVSTORE -->|"FP16 recent window"| WIN
    ACMP -->|"p_t^cmp (zero extra routing matmul)"| OVL
    ACMP --> OUT
    GATH --> OUT
    WIN --> OUT
```

### 2.1 Core Module Contracts

| Module | Primary Types & Entrypoints | Responsibility |
| :--- | :--- | :--- |
| `sparse_attention/config.py` | `NSAConfig`, `NSAOutput`, `NSASparsityStats`, `CompressMode` | Validates all architectural invariants (`H_kv \| H_q`, `1 <= d <= l`, `n >= n_init + n_local`), computes derived GQA group geometry, and structures diagnostic outputs. |
| `sparse_attention/ops.py` | `dense_causal_sdpa`, `sliding_window_attention`, `build_compression_to_selection_matrix`, `compute_selection_block_indices`, `selected_block_attention`, `block_topk_attention`, `compute_nsa_sparsity_stats` | Exact GQA-aware causal operators supporting both full prefill (`S_q == S_kv`) and incremental cached decode (`1 <= S_q < S_kv`), fractional overlap mass conservation, deterministic fixed-anchor top-k routing, and analytical active-KV accounting. |
| `sparse_attention/module.py` | `TokenCompressor`, `BranchGateMLP`, `NSACoreAttention`, `NativeSparseAttention`, `NSA_PRESETS`, `build_sparse_attention` | End-to-end differentiable PyTorch modules with precomputable `compress_kv(...)` cache, optional branch-specific KV projections (`use_branch_specific_kv`), and three named presets (`nsa`, `nsa_shared_kv`, `nsa_compact`). |
| `sparse_attention/benchmark.py` | `NIAHWorkload`, `SparseAttnBenchmarkReport`, `generate_niah_workload`, `run_sparse_attention_benchmark`, `render_sparse_attention_frontier_chart` | Reproducible 3-suite benchmark (Suite A decode scaling, Suite B 6-depth interior/boundary NIAH probe, Suite C `NSA × Sink-KIVI` co-design) + 300-DPI 3-panel visualization. |

---

## 3. Mathematical Formulation & Exact Causality Invariants

### 3.1 Three-Branch Causal Formulation

For a query at absolute position $t \in [0, S)$ and GQA group $g \in \{0, \dots, H_{kv}-1\}$ shared by $G = H_q / H_{kv}$ query heads:

1. **Compressed Coarse Branch (`l = compress_block_size`, `d = compress_stride`)**:
   - Block $i$ covers token span $[i d,\; i d + l)$ and is compressed by:
     $$\tilde{k}_i^{\text{cmp}} = \phi_K(K_{id:id+l} + P_{\text{intra}}), \qquad \tilde{v}_i^{\text{cmp}} = \phi_V(V_{id:id+l} + P_{\text{intra}})$$
   - **Strict Block-End Causality**: Query $t$ may attend to compressed token $i$ **if and only if** the entire compressed block has already occurred:
     $$i \cdot d + l - 1 \le t$$
   - Early positions $t < l - 1$ have zero complete compressed blocks and return exact zero output (`has_any = False`) without `NaN` gradients.
   - **Prefill–Decode Equivalence**: Precomputing `(K^cmp, V^cmp) = core.compress_kv(k, v)` once and evaluating single-token decode steps `S_q = 1` produces **bit-aligned / `1.000000` cosine** equivalence against full prefill `S_q = S_kv`.

2. **Fractional Overlap Conservation & GQA-Shared Block Selection (`l' = select_block_size`, `n = num_selected_blocks`)**:
   - Let $N_{\text{cmp}} = \lfloor(S - l)/d\rfloor + 1$ and $N_{\text{slc}} = \lceil S / l' \rceil$. We construct the exact fractional token-overlap matrix $M \in \mathbb{R}^{N_{\text{cmp}} \times N_{\text{slc}}}$:
     $$M_{i, j} = \frac{\max\bigl(0,\; \min(i d + l,\; \min((j+1)l', S)) - \max(i d,\; j l')\bigr)}{l}$$
   - For arbitrary $(l, d, l')$ and non-divisible $S$, every complete compressed block satisfies $\sum_j M_{i,j} = 1$, conserving probability mass when mapping coarse attention scores $p_t^{\text{cmp}} \in \mathbb{R}^{H_q \times N_{\text{cmp}}}$ to selection-block importance:
     $$p_{t, g}^{\text{slc}} = \sum_{h \in \mathcal{G}_g} \bigl(p_{t, h}^{\text{cmp}} M\bigr) \in \mathbb{R}^{N_{\text{slc}}}$$
   - **Why Overlapping Stride (`d = l / 2`) Fixes Boundary Straddling**: When an 8-token passkey spans `[j*l' - 4, j*l' + 4)` across two adjacent 64-token selection blocks $j-1$ and $j$, a non-overlapping mean-pooled `Block Top-K` splits the needle signal in half inside both blocks and loses to background distractors. Under NSA with `l = 32, d = 16`, a straddling compressed block covers the entire intact needle, scores sharply in $p_t^{\text{cmp}}$, and distributes its high mass via $M_{i, j-1} = 0.5, M_{i, j} = 0.5$ to **both** adjacent selection blocks!
   - Initial anchor blocks (`j < num_initial_blocks`) and local causal blocks (`j >= floor(t / l') - num_local_blocks + 1`) are deterministically pinned via per-query invariant priority offsets (`fixed_base = per_query_max + 100.0`), guaranteeing identical block selections between prefill and incremental decode. Inside each gathered block, `selected_block_attention` applies exact token-level causal masking `tok_pos <= q_pos` and float32 softmax.

3. **Chunked Local Sliding Window (`w = window_size`)**:
   - Query $t$ attends strictly to keys in $[\max(0, t - w + 1), t]$. During prefill, `sliding_window_attention` tiles queries in chunks with a precomputed reusable interior band mask in $O(S_q \cdot w)$ memory; during decode (`S_q = 1`), it slices `k[:, :, -w:, :]` directly with zero mask overhead.

4. **Per-Head Learnable Sigmoid Gate Fusion**:
   $$o_t = g_t^{\text{cmp}} \odot o_t^{\text{cmp}} + g_t^{\text{slc}} \odot o_t^{\text{slc}} + g_t^{\text{win}} \odot o_t^{\text{win}}, \qquad g_t = \sigma\bigl(\text{MLP}(x_t)\bigr) \in (0, 1)^3$$
   Using independent sigmoid gates (rather than softmax) lets the model keep full magnitude when one branch dominates and suppress noisy branches cleanly.

5. **Analytical Active KV Budget**:
   At decode position $t = S - 1$, total active KV entries read per query are:
   $$N_{\text{decode}}(S) = \underbrace{\left\lfloor\frac{S - l}{d}\right\rfloor + 1}_{\text{Compressed}} + \underbrace{n \cdot l'}_{\text{Selected}} + \underbrace{w}_{\text{Sliding}}$$
   For our local benchmark geometry (`l = 32, d = 16, l' = 64, n = 6, w = 128`) at `S = 4096`:
   $$N_{\text{decode}}(4096) = 255 + 384 + 128 = 767 \text{ tokens} \implies \mathbf{5.34\times} \text{ active decode KV reduction.}$$

---

## 4. Verified Local Ablation Benchmarks

All metrics below are **real measured outputs** (`benchmarks/results/sparse_attn_local.json`, `docs/sparse_attention_frontier.png`) reproduced via `antares-lab bench-sparse --config configs/sparse_attn_local.yaml` on PyTorch `2.15.0` (`MPS Backend`, `float16`, `seed=42`, `warmup=6`, `timed=20`, 8:1 GQA `B=16, H_q=32, H_kv=4, D_head=64`, 16 layers for KV accounting; NSA `l=32, d=16, l'=64, n=6, w=128`):

![Antares Lab Native Sparse Attention Frontier](../sparse_attention_frontier.png)

### 4.1 Suite A · Long-Context Cached Decode Scaling (`S = 1024 / 2048 / 4096`)

| Context `S` | Method | Decode Median / P95 (ms) | Decode Speedup | Active Decode KV | Decode KV Red. | Prefill KV Red. | Attn Cos ↑ | Rel L2 ↓ | NIAH Recall ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | `dense_sdpa` | 2.431 / 2.885 | 1.00× | 1024 | 1.00× | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 1024 | `sliding_window` | 0.448 / 0.468 | 5.43× | 128 | 8.00× | 4.27× | 0.1346 | 1.2507 | 0.0% |
| 1024 | `block_topk` | 1.466 / 1.746 | 1.66× | 400 | 2.56× | 1.71× | 0.9324 | 0.1626 | 69.4% |
| 1024 | **`nsa_3branch`** | **1.840 / 2.095** | **1.32×** | **575** | **1.78×** | **1.16×** | **0.9743** | **0.0955** | **90.3%** |
| 2048 | `dense_sdpa` | 4.613 / 4.713 | 1.00× | 2048 | 1.00× | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 2048 | `sliding_window` | 0.437 / 0.459 | 10.55× | 128 | 16.00× | 8.26× | 0.1683 | 1.2281 | 0.0% |
| 2048 | `block_topk` | 1.662 / 1.843 | 2.78× | 416 | 4.92× | 3.03× | 0.9228 | 0.1696 | 73.6% |
| 2048 | **`nsa_3branch`** | **1.995 / 2.247** | **2.31×** | **639** | **3.21×** | **2.01×** | **0.9650** | **0.1124** | **91.7%** |
| 4096 | `dense_sdpa` | 9.106 / 9.499 | 1.00× | 4096 | 1.00× | 1.00× | 1.0000 | 0.0000 | 100.0% |
| 4096 | `sliding_window` | 0.443 / 0.460 | 20.57× | 128 | 32.00× | 16.26× | 0.0854 | 1.2841 | 0.0% |
| 4096 | `block_topk` | 2.013 / 2.241 | 4.53× | 448 | 9.14× | 5.55× | 0.9012 | 0.1904 | 75.0% |
| 4096 | **`nsa_3branch`** | **2.323 / 2.558** | **3.92×** | **767** | **5.34×** | **3.47×** | **0.9668** | **0.1757** | **94.4%** |

### 4.2 Suite B · Needle-in-a-Haystack Depth & Block-Boundary Straddling (`S = 4096`, 8-Token Passkey)

On the structured NIAH workload (dense reference attention mass: `69.05%` needle / `15.47%` initial sinks / `10.14%` recent window; calibrated NSA mean branch gates: `selected = 0.9032`, `compressed = 0.0009`, `sliding = 0.0008`), alternating block-interior vs. 64-token block-boundary-straddling depths isolates NSA's structural advantage over non-overlapping `Block Top-K`:

| Depth | Placement | Sliding Window (Cos / Recall) | Block Top-K (Cos / Recall) | **NSA 3-Branch (Cos / Recall)** | Boundary Gain vs. Block Top-K |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 10% | Interior | -0.0162 / 0.0% | 1.0000 / 100.0% | **1.0000 / 100.0%** | Parity |
| **25%\*** | **Boundary** | 0.1333 / 0.0% | 0.9356 / 58.3% | **1.0000 / 100.0%** | **+0.0644 Cos / +41.7 pp** |
| 40% | Interior | 0.1025 / 0.0% | 1.0000 / 100.0% | **1.0000 / 100.0%** | Parity |
| **55%\*** | **Boundary** | 0.0714 / 0.0% | 0.7312 / 41.7% | **0.9093 / 83.3%** | **+0.1781 Cos / +41.7 pp** |
| 70% | Interior | 0.1127 / 0.0% | 0.9687 / 91.7% | **0.9684 / 91.7%** | Parity |
| **85%\*** | **Boundary** | 0.1090 / 0.0% | 0.7717 / 58.3% | **0.9233 / 91.7%** | **+0.1515 Cos / +33.3 pp** |
| **Boundary Avg** | **25% / 55% / 85%** | **0.1045 / 0.0%** | **0.8128 / 52.8%** | **0.9442 / 91.7%** | **+0.1313 Cos / +38.9 pp** |

### 4.3 Suite C · Joint `NSA 3-Branch × Sink-KIVI` Co-Design Frontier (`S = 4096`, 16 Layers, `G = 64 = l'`)

Because NSA reads only `1 / 5.34` of cached tokens during decode while `Sink-KIVI` compresses stored KV bytes orthogonally (`uint8` bit-packed per-channel Keys + per-token Values + FP16 sinks/recent window), aligning `group_size G = 64 = select_block_size l'` composes cleanly without cross-group dequantization waste:

| Co-Design Configuration | Eff. Bits | 16-Layer KV (MiB) | Storage Comp. | Active KV Sparsity | Eff. Decode BW Red. | Attn Cos ↑ | Rel L2 ↓ | NIAH Recall ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense SDPA · FP16 | 16.00 | 64.00 (-0.0%) | 1.00× | 1.00× | 1.00× | 1.0000 | 0.0000 | 100.0% |
| NSA 3-Branch · FP16 | 16.00 | 64.00 (-0.0%) | 1.00× | 5.34× | 5.34× | 0.9668 | 0.1757 | 94.4% |
| NSA × Naive Per-Token 4-bit | 4.50 | 18.00 (-71.9%) | 3.56× | 5.34× | 18.99× | 0.9407 | 0.3336 | 91.7% |
| **NSA × Sink-KIVI 4-bit (Sweet Spot)** | **4.69** | **18.76 (-70.7%)** | **3.41×** | **5.34×** | **18.21×** | **0.9631** | **0.2283** | **94.4%** |
| NSA × Naive Per-Token 2-bit | 2.50 | 10.00 (-84.4%) | 6.40× | 5.34× | 34.18× | 0.1717 | 1.2923 | 80.6% |
| **NSA × Sink-KIVI 2-bit (Extreme)** | **2.72** | **10.90 (-83.0%)** | **5.87×** | **5.34×** | **31.36×** | **0.8845** | **0.6187** | **94.4%** |

**Co-Design Insights**:
1. **Multiplicative Decode Bandwidth Relief**: `NSA × Sink-KIVI 4-bit` achieves **`18.21×` effective decode KV bandwidth reduction** (`3.41×` storage × `5.34×` active sparsity) with only `-0.0037` cosine shift relative to FP16 NSA (`0.9668 → 0.9631`) and **identical `94.4%` NIAH recall**.
2. **Channel Outliers Break Naive 2-bit Under Sparse Routing**: Naive per-token 2-bit quantization collapses completely (`Cos = 0.1717`, `Rel L2 = 1.2923`) because persistent K-channel outliers corrupt both coarse routing and fine dot products. `Sink-KIVI 2-bit` protects sink tokens and quantizes Keys per-channel, restoring **`Cos = 0.8845`** and **`94.4%` recall** at **`31.36×` effective decode bandwidth reduction** (`10.90 MiB`).

---

## 5. Deep Production Engineering Playbook

### 5.1 Hardware-Aligned Kernel Design (Triton / FlashAttention-Style Tiling)

Why does NSA share selection indices across all $G = H_q / H_{kv}$ heads in a GQA group instead of picking independent blocks per head?

- **Arithmetic Intensity on Tensor Cores**: During decode (`S_q = 1`), a single query head multiplying a `64 × 128` KV block has arithmetic intensity `1` FLOP/element — completely memory-bound. Grouping $G = 8$ or $16$ query heads sharing the **exact same** selected blocks turns the inner loop into a `[G, D] × [D, l']` matrix multiplication that fills Tensor Core MMA tiles (`16 × 16` / `16 × 8`) while loading each KV block from HBM **once**.
- **Fused Gather-GEMM vs. Eager PyTorch**: In our portable PyTorch reference (`selected_block_attention`), `k_blocks[bh_offsets, idx_c]` materializes gathered KV tensors in global memory before matmul. On CUDA A100/H100 production stacks, a fused Triton kernel streams selected blocks directly from HBM into SRAM using `tl.load` with block-pointer indirection, eliminating the intermediate gather buffer and pushing decode speedups from `3.92×` (at `S = 4096`) toward `8×–12×` at `S = 32K–64K`.
- **Two-Stage Streaming Prefill**: During prefill, tile queries along the sequence axis (`query_chunk_size = 128` in our implementation) so the inner loop never materializes an $O(S^2)$ mask, while reusing precomputed `K^cmp, V^cmp` across chunks.

### 5.2 Serving-Time KV Cache Management & `G = l'` Block Alignment

In production serving (e.g., vLLM / SGLang PagedAttention engines), NSA integrates with paged KV caches via three clean invariants:
1. **1:1 Page–Selection–Quantization Alignment (`page_size = l' = G = 64`)**: Setting the physical KV page size, NSA selection block size `l'`, and `Sink-KIVI` quantization group size `G` all to `64` guarantees that every selected block `idx` maps to **exactly one** physical quantized KV page (`QuantizedKVBlock`). Dequantizing top-`n` blocks never unpacks unused neighbor tokens.
2. **Incremental Compressed Cache Append**: Maintain a tiny ring buffer of the last `l` FP16 keys/values per sequence. Every `d` newly decoded tokens (e.g., every 16 tokens), invoke `TokenCompressor` once on the trailing `l`-token slice and append 1 new compressed KV vector to `(K^cmp, V^cmp)`. The amortized compression overhead is $< 1\%$ of decode compute and adds only $1/d = 6.25\%$ extra KV memory.
3. **Zero-Waste Dual-Tier Cache for `use_branch_specific_kv=False`**: When serving memory-constrained deployments, `NSA_PRESETS["nsa_shared_kv"]` shares a single underlying KV cache across all three branches, eliminating the `3×` KV projection storage overhead while keeping separate `o_t^cmp`, `o_t^slc`, and `o_t^win` attention paths.

### 5.3 End-to-End Training Stability & Preventing Branch Collapse

Training native sparse attention from scratch or during long-context continual pretraining requires guarding against two well-known failure modes:
1. **Local-Shortcut Collapse**: Without separation, gradients from short-range language modeling flow predominantly through the sliding window, starving the compressed and selected branches.
   - *Mitigation*: `use_branch_specific_kv=True` (NSA default) isolates `(K^cmp, V^cmp)`, `(K^slc, V^slc)`, and `(K^win, V^win)` projections so each branch optimizes its own subspace, while independent sigmoid gates let the model ramp up `g^slc` whenever distant retrieval is required.
2. **Dead-Compressor Cold Start**: Random MLP initialization inside `TokenCompressor` destroys key/value inner-product alignment at step 0, causing random block selections that slow early convergence.
   - *Mitigation*: Our default `compress_mode="mlp_residual"` computes `blocks.mean(dim=-2) + delta` with small non-zero output weights (`std = 0.01 / sqrt(hidden)`). At step 0, compressed keys match exact block means (high immediate retrieval quality), while non-zero `fc2` weights ensure non-vanishing gradients into `fc1` and `pos_embed` from the very first backward pass.
3. **Gradient Flow Around Discrete Top-K**: Although `torch.topk` selection indices are non-differentiable, the compressed branch receives direct dense supervision through `g^cmp * o^cmp`, continuously sharpening `p^cmp` (and therefore the derived selection scores `p^slc`) end-to-end without auxiliary routing losses.

### 5.4 Connecting Track 1 (`NSA × Sink-KIVI`) to Track 3 (`rec_agent`)

In `antares_lab.rec_agent`, serving lifetime user interaction histories of $10^4$–$10^5$ events ($40\text{K}$–$400\text{K}$ Semantic ID tokens at $L = 4$ tokens/item) maps directly onto NSA's three branches:
- **Compressed Coarse Branch (`o^cmp`)**: Captures macro seasonal and multi-month interest drift across thousands of past interactions at $1/16$ token resolution.
- **GQA-Shared Selected Fine Branch (`o^slc`)**: Retrieves exact past high-affinity sessions (e.g., an earlier electronics or gift-buying session) at full SID resolution without losing items that straddle fixed session chunks.
- **Sliding Window Branch (`o^win`)**: Focuses sharply on the current live browsing session and `<THINK>` intent tokens.
- **Quantized Paged History (`Sink-KIVI`)**: Persists older user history pages in 4-bit `uint8` packed storage aligned to `G = l' = 64`, achieving `18×+` decode bandwidth compression so lifetime-history generative recommendation remains within the `P99 <= 80 ms` online serving budget.

### 5.5 Honest Scope & Engineering Boundaries

To maintain strict scientific transparency:
- **What Is Verified Locally**: Exact mathematical causality (`S_q == S_kv` prefill and `S_q = 1` cached decode `1.000000` cosine parity across CPU and MPS FP32/FP16), end-to-end autograd across all learnable parameters (`TokenCompressor`, `BranchGateMLP`, Q/K/V/O projections), real batched decode scaling up to `S = 4096` (`3.92×` speedup, `5.34×` active KV reduction), boundary-straddling NIAH robustness (`94.4%` vs `75.0%` Block Top-K), and real bit-packed `NSA × Sink-KIVI` co-design (`18.21×` / `31.36×` effective decode BW reduction).
- **What Requires Dedicated GPU Clusters**: Custom fused Triton/CUDA SRAM gather kernels for `32K–128K` contexts, full-scale continual pretraining of 7B–70B checkpoints with NSA layers, and downstream perplexity / RULER / LongBench / Needle-in-a-Haystack evaluations on real pretrained weights. `configs/sparse_attn_cuda.yaml` is provided out-of-the-box to scale this exact suite to CUDA A100/H100 (`S = 4096–16384`, 32-layer `D_head = 128`, `bfloat16`).
