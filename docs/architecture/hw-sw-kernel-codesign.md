# Architecture Blueprint RFC: AI-Driven HW/SW Co-Design — Fused Attention / `Sink-KIVI` Kernel Synthesis, Differential Verification & Arbor Search

**Status**: Implemented & Benchmarked (`antares_lab.kernels`, `v0.7.0`)  
**Paradigm**: Structured Schedule IR (`FusedAttentionSchedule`) + Zero-Materialization Bit-Packed `Sink-KIVI` Tiled Decode + Algebraic Per-Channel Key Dot-FMA Fusion + Deterministic Triton AST/SRAM Safety Linter + Multi-Regime Differential Numerical Equivalence & *Integer Alibi* Top-1 Gate + Verifier-Gated Arbor UCB1 Optimization-Tree Search  
**Execution Targets**: CUDA + Triton (`A100` / `H100` / `B200`) / MPS / CPU (`PyTorch >= 2.2`)

---

## 1. Executive Summary

Autoregressive long-context LLM/VLM decoding is overwhelmingly **memory-bandwidth bound**. Compressing the KV cache with `Sink-KIVI` (`v0.2`–`v0.6`) reduces stored memory footprint by `3×–5×` at 4-bit/2-bit precision, yet naively executing quantized decode via an **unfused `cache.materialize() + SDPA` pipeline** surrenders most of the potential bandwidth win:

1. **Unfused HBM Write-Amplification & Scratchpad Explosion**: Calling `cache.materialize()` reads bit-packed `uint8` codes + FP16 group metadata, writes the entire dequantized FP16 `K`/`V` sequence back to HBM, and then re-reads full FP16 `K`/`V` inside SDPA. At `S = 4,096` (`B = 2, H_kv = 4, D = 64`), unfused materialization allocates **`16,384 KB`** of transient FP16 scratchpad per layer and multiplies HBM traffic by **`6.99×` (4-bit)** to **`10.63×` (2-bit)** at `S = 16,384` compared with streaming tiles directly into registers/SRAM.
2. **Low-Batch SM Starvation Without Split-KV**: In low-batch GQA decoding (`B = 2, H_kv = 4`), launching one thread block per `(batch, kv_head)` activates only 8 CTAs on a 132-SM `H100 SXM` or 148-SM `B200 SXM` (`8.0%` SM wave efficiency), leaving >90% of GPU memory channels idle unless the KV sequence is partitioned via **Split-KV** (`FlashDecoding`) with exact log-sum-exp reduction.
3. **Reliability & Reward-Hacking Hazards in Automated Kernel Synthesis**: Recent agentic kernel-synthesis research (*Arbor*, *TritonForge*, *µSmith*, *LARK*, *The Integer Alibi*) demonstrates that unconstrained LLM-generated GPU kernels frequently introduce silent out-of-bounds reads (unmasked `tl.load` on non-power-of-two lengths), illegal host synchronization inside `@triton.jit` (`torch.*`/`.item()`), SRAM overflows exceeding hardware limits, or subtle "reward hacks" (e.g., silently dropping `DivMerge` `log(token_weights)` bias or rounding tails) that pass naive random-input smoke checks while corrupting downstream token selection.

**Antares Lab `v0.7.0`** delivers a self-contained, hardware-portable **closed-loop HW/SW co-design stack** in `src/antares_lab/kernels/` that addresses all three bottlenecks:

- **Zero-Materialization Tiled Online-Softmax & `Sink-KIVI` Decode (`fused_sink_kivi.py`)**: Implements `fused_online_sdpa` (with FlashAttention-2 recomputation autograd backward computing exact `dQ/dK/dV` without materializing the `Q × S` probability matrix) and `fused_sink_kivi_decode_attention` (operating directly on bit-packed `QuantizedKVCache` / `QuantizedKVBlock` with **0 calls to `cache.materialize()`**, algebraic per-channel Key Dot-FMA fusion `q · (c*s + z) = (q*s) · c + (q · z)`, native `DivMerge` `log(token_weights)` fusion, Split-KV exact LSE reduction, and recomputation backward `dQ`). At `S = 4,096`, `BN = 32` slashes peak scratchpad by **`128.0×`** (`16,384 KB → 128 KB`), and `BN = 64` + `Split-KV = 4` + `DivMerge` achieves **`85.3×`** scratchpad reduction (`192 KB`) with worst absolute error **`1.49e-07`**, cosine **`1.000000`**, and **`100.0%`** Top-1 argmax parity.
- **Schedule-Specialized Triton Synthesizer & Deterministic Dual Gate (`triton_codegen.py` + `verifier.py`)**: Synthesizes compilable ~236-line dual `@triton.jit` decode + Split-KV reduction kernels with **`11/11` masked `tl.load`** (0 unmasked) guarded by a deterministic AST/SRAM safety linter (`lint_triton_kernel_source`) and a multi-regime differential numerical verifier (`KernelEquivalenceVerifier`) spanning non-power-of-two shapes, extreme `±12` logit spikes, zero-variance (`scale == 0`) quantization groups, streaming append, backward gradients, and *The Integer Alibi* projected Top-1 argmax stability. Across all 5 local regimes, **`29/29`** equivalence cases pass (worst forward **`9.36e-06`**, worst backward **`2.67e-05`**, Top-1 **`100.0%`**), and **`4/4` (100%)** injected adversarial faults (unmasked `tl.load`, host `torch.item()`, A100 SRAM overflow, silently dropped `DivMerge` weights) are deterministically rejected.
- **Verifier-Gated Arbor UCB1 Optimization-Tree Search & Analytical Roofline (`specs.py` + `verifier.py`)**: Models `A100 SXM` / `H100 SXM` / `B200 SXM` / `generic_gpu` / `cpu_ref` hardware profiles (`HardwareProfile`) and optimizes `FusedAttentionSchedule` via UCB1 tree search (`ArborKernelSearchOptimizer`), strictly enforcing **zero reward (`0.0`)** on any static lint or numerical equivalence failure. At `S = 16,384` (18 evaluations), Arbor pushes `H100` 4-bit speedup from `6.91×` to **`28.45×`** (`6.99×` HBM cut, `97.0%` SM efficiency), `H100` 2-bit to **`30.76×`** (beating Random `29.54×`, `10.63×` HBM cut), `B200` 4-bit to **`14.89×`**, and `B200` 2-bit to **`15.20×`** (beating Random `13.63×`, `10.63×` HBM cut), paired with a manual-only H100/B200 CUDA + Triton reproduction script (`benchmarks/cloud_gpu/run_kernel_codesign_h100.sh`, estimated `$0.35–$0.75/run` on H100).

---

## 2. End-to-End Closed-Loop Co-Design Architecture

```mermaid
flowchart TD
    subgraph Spec["1. Hardware Profile & Structured Schedule IR"]
        HW["HardwareProfile\nA100 / H100 / B200 / generic_gpu / cpu_ref\nHBM BW, FP16 TFLOPS, SRAM/SM, SMs"]
        IR["FusedAttentionSchedule IR\nblock_m, block_n, block_d, num_warps,\nnum_stages, split_kv, fuse_dequant,\nfuse_token_weights, use_dot_fma_fusion"]
        HW --> IR
    end

    subgraph Synth["2. Dual-Backend Synthesis & Execution"]
        PY["PyTorch Zero-Materialization Reference\nfused_online_sdpa + fused_sink_kivi_decode_attention\n(CPU / MPS / CUDA + Recomp Backward)"]
        TRI["synthesize_triton_sink_kivi_kernel()\nDual @triton.jit Decode + Split-KV Reduce\n(11/11 Masked tl.load, Zero HBM Materialize)"]
        IR --> PY
        IR --> TRI
    end

    subgraph DualGate["3. Zero-Reward-Hacking Dual Verification Gate"]
        AST["Gate 1: Static Safety & Hardware Linter\nlint_triton_kernel_source() + validate_for_workload()\nBlocks: unmasked tl.load, torch.*/.item(),\nunbounded while, SRAM/Warp overflow"]
        DIFF["Gate 2: Differential Numerical Verifier\nKernelEquivalenceVerifier (29 cases)\nNon-pow2, +/-12 spikes, scale=0, DivMerge,\nFwd+Bwd dQ/dK/dV, Top-1 Argmax Parity"]
        TRI --> AST
        PY --> DIFF
    end

    subgraph Search["4. Verifier-Gated Arbor UCB1 Tree Search"]
        REJ["Hard Rejection\nReward = 0.0\nPruned from Frontier"]
        ROOF["Analytical Roofline / Live Triton Bench\nestimate_fused_attention_roofline()\nHBM Cut x SM Wave Efficiency"]
        UCB["ArborKernelSearchOptimizer (UCB1)\nMutate block_n, split_kv, warps, stages, Dot-FMA\nSelect Best Verified Kernel + Triton Artifact"]
        AST -->|"Fail"| REJ
        DIFF -->|"Fail"| REJ
        AST -->|"Pass"| DIFF
        DIFF -->|"Pass"| ROOF --> UCB -->|"Next Mutation"| IR
    end
```

### 2.1 Core Module Contracts (`src/antares_lab/kernels/`)

| Module | Primary Types & Entrypoints | Responsibility |
| :--- | :--- | :--- |
| `kernels/specs.py` | `HardwareProfile`, `HARDWARE_PROFILES`, `get_hardware_profile`, `FusedAttentionSchedule`, `RooflineEstimate`, `estimate_fused_attention_roofline` | Hardware-neutral architecture profiles (`a100_sxm`, `h100_sxm`, `b200_sxm`, `generic_gpu`, `cpu_ref`), validated power-of-two schedule IR with exact per-CTA shared memory estimation & legality checks, and analytical HBM-traffic + SM wave-efficiency Roofline estimator. |
| `kernels/fused_sink_kivi.py` | `FusedDecodeTelemetry`, `fused_online_sdpa`, `fused_sink_kivi_decode_attention` | Hardware-portable tiled online-softmax GQA SDPA (with FlashAttention-2 recomputation backward for `dQ/dK/dV`) and streaming zero-materialization 2/4/8-bit `Sink-KIVI` decode kernel supporting algebraic per-channel Key Dot-FMA fusion, `DivMerge` `log(token_weights)`, Split-KV LSE reduction, and exact `dQ` backward. |
| `kernels/triton_codegen.py` | `TritonLintReport`, `SynthesizedKernel`, `synthesize_triton_sink_kivi_kernel`, `lint_triton_kernel_source`, `KernelBackendRegistry`, `build_default_kernel_registry`, `is_triton_cuda_available` | Schedule-specialized Triton `@triton.jit` source generator (decode + Split-KV reduction), deterministic Python-AST static safety linter (masked loads, zero host sync, bounded loops, SRAM limits), and pluggable backend dispatch registry. |
| `kernels/verifier.py` | `EquivalenceTolerances`, `EquivalenceCaseResult`, `EquivalenceReport`, `KernelEquivalenceVerifier`, `compare_tensor_equivalence`, `SearchNodeRecord`, `ArborSearchResult`, `ArborKernelSearchOptimizer` | High-precision differential oracle (`FP64` on CPU / `FP32` on accelerators), adversarial multi-regime numerical & Top-1 argmax verifier, and verifier-gated UCB1 optimization-tree optimizer with zero-reward-hacking enforcement. |
| `kernels/benchmark.py` | `KernelCodesignBenchmarkReport`, `load_kernel_codesign_config`, `run_kernel_codesign_benchmark`, `plot_kernel_codesign_frontier` | End-to-end 4-suite benchmark harness (`configs/kernel_codesign_{local,cuda}.yaml`), 300-DPI 4-panel chart renderer (`docs/kernel_codesign_frontier.png`), live CUDA+Triton Suite D probe, and `antares-lab bench-kernels` CLI backend. |

---

## 3. Mathematical Formulation & Correctness Invariants

### 3.1 Safe Online Softmax & FlashAttention-2 Recomputation Backward

For query tile $Q_i \in \mathbb{R}^{B_m \times D}$ streaming over KV tiles $(K_j, V_j)$ of width $B_n$, each tile produces scaled logits $S_{ij} = \frac{Q_i K_j^\top}{\sqrt{D}} + \log(\max(w_j, 10^{-6}))$ (with causal mask $-\infty$ applied where $k > q_{\text{pos}}$). To eliminate `(-inf) - (-inf) = NaN` hazards on fully masked prefix rows while maintaining FP32 accumulation:

$$m_i^{\text{new}} = \max(m_i^{\text{old}}, \max_c S_{ij,c}), \qquad \alpha_i = \begin{cases} \exp(m_i^{\text{old}} - m_i^{\text{new}}) & \text{if both finite} \\ 0 & \text{if } m_i^{\text{old}} = -\infty \text{ and tile valid} \\ 1 & \text{if tile fully masked} \end{cases}$$

$$P_{ij} = \mathbb{I}[\text{finite}(S_{ij})]\cdot\exp(S_{ij} - m_i^{\text{new}}), \qquad \ell_i^{\text{new}} = \alpha_i \ell_i^{\text{old}} + \sum_c P_{ij,c}, \qquad \text{acc}_i^{\text{new}} = \alpha_i \text{acc}_i^{\text{old}} + P_{ij} V_j$$

Finalizing outputs $O_i = \text{acc}_i / \ell_i$ and $\text{LSE}_i = m_i + \log(\ell_i)$ allows exact **FlashAttention-2 recomputation backward** (`_FusedOnlineSDPAFn.backward`) without storing $P \in \mathbb{R}^{Q \times S}$: precomputing $D_i = \langle \mathrm{d}O_i, O_i \rangle$ and streaming tiles once reconstructs $P_{ij} = \exp(S_{ij} - \text{LSE}_i)$, $\mathrm{d}S_{ij} = P_{ij}(\mathrm{d}O_i V_j^\top - D_i)$, and exact $\mathrm{d}Q, \mathrm{d}K, \mathrm{d}V$ (reducing across GQA repeats $G = H_q / H_{kv}$).

### 3.2 Zero-Materialization 3-Segment `Sink-KIVI` Decode & Algebraic Dot-FMA Fusion

A `QuantizedKVCache` stores three contiguous physical segments:
1. **FP16 Attention Sinks** ($S_{\text{sink}}$ tokens): streamed directly without unpacking.
2. **Bit-Packed Middle Segment** ($S_{\text{mid}}$ tokens, 2/4/8-bit `uint8`): per-channel grouped Keys $(c_K, s_K, z_K)$ and per-token grouped Values $(c_V, s_V, z_V)$, unpacked **strictly one `block_n` slice at a time** so peak scratchpad is $O(B \cdot H_{kv} \cdot B_n \cdot D)$ independent of total sequence length $S$ (**`128.0×`** lower at `S = 4096, BN = 32`).
3. **FP16 Recent Window** ($S_{\text{recent}}$ tokens): streamed directly at full precision.

When `schedule.use_dot_fma_fusion = True`, per-channel grouped Key dequantization $\hat{K}_{d,t} = c_{d,t} \cdot s_{d,g(t)} + z_{d,g(t)}$ is algebraically folded into the query dot product:

$$q \cdot \hat{K}_{:,t} = \sum_{d=0}^{D-1} q_d \bigl(c_{d,t} s_{d,g(t)} + z_{d,g(t)}\bigr) = \sum_{d=0}^{D-1} (q_d s_{d,g(t)})\, c_{d,t} + \sum_{d=0}^{D-1} q_d z_{d,g(t)}$$

Across a group of $G$ consecutive tokens sharing the same $(s_{:,g}, z_{:,g})$, both the scaled query vector $q \odot s_{:,g}$ and the zero-point offset scalar $q \cdot z_{:,g}$ are invariant across all $G$ tokens in the group, cutting in-register Key dequantization ALU ops in half (`2 → 1 op/elem`) while remaining bit-level equivalent up to FP32 FMA rounding (`max_abs <= 1.49e-07`).

### 3.3 Exact Split-KV Log-Sum-Exp Reduction & Roofline Wave-Efficiency Model

Partitioning the KV sequence into $P = \text{split\_kv}$ disjoint spans yields partial outputs $(O^{(p)}, \text{LSE}^{(p)})$ per partition $p \in \{1, \dots, P\}$. Exact global reduction computes:

$$M = \max_p \text{LSE}^{(p)}, \qquad w_p = \exp(\text{LSE}^{(p)} - M), \qquad O = \frac{\sum_{p=1}^{P} w_p O^{(p)}}{\sum_{p=1}^{P} w_p}, \qquad \text{LSE} = M + \log\!\left(\sum_{p=1}^{P} w_p\right)$$

On a GPU with $N_{\text{SM}}$ streaming multiprocessors and HBM bandwidth $B_{\text{HBM}}$, launching $N_{\text{CTA}} = B \cdot H_{kv} \cdot \lceil Q / B_m \rceil \cdot P$ thread blocks fills $W = \lceil N_{\text{CTA}} / N_{\text{SM}} \rceil$ waves with wave fill $f_{\text{SM}} = N_{\text{CTA}} / (W \cdot N_{\text{SM}})$. In `estimate_fused_attention_roofline`, fused HBM bytes drop from:

$$\text{Bytes}_{\text{unfused}} = B_Q + B_O + B_{\text{edge}} + B_{\text{mid,quant}} + \mathbf{2\,B_{\text{mid,FP16}}} \quad \longrightarrow \quad \text{Bytes}_{\text{fused}} = B_Q + B_O + B_{\text{edge}} + B_{\text{mid,quant}} + B_{\text{split}}$$

Combining HBM traffic elimination (`6.99×` at 4-bit, `10.63×` at 2-bit for `S = 16,384`) with Split-KV SM occupancy recovery (`8.0% → 97.0%` on `H100 SXM` at `P = 16`) explains why analytical decode speedup scales super-linearly with context length, while short contexts (`S = 1,024`) penalize excessive `split_kv` due to the extra `3.5 μs` reduction launch and partial writeback overhead.

### 3.4 Dual-Gate Anti-Reward-Hacking Contract & Arbor UCB1 Search

Every candidate schedule $s$ explored by `ArborKernelSearchOptimizer` undergoes **two mandatory sequential gates** before receiving any performance score:

1. **Gate 1 — Static AST & Hardware Legality (`lint_triton_kernel_source` + `validate_for_workload`)**: Parses the synthesized Triton Python source via `ast.parse` and enforces: (a) at least one `@triton.jit` kernel, (b) **zero unmasked `tl.load` calls** (every `tl.load` must supply explicit `mask=` to guard non-power-of-two tail lengths), (c) zero forbidden host calls (`torch.*`, `.item()`, `.cpu()`, `.numpy()`), (d) zero unbounded `while` loops inside kernels, (e) valid `block_d >= head_dim`, `num_warps <= max_warps`, and per-CTA SRAM $\le \text{hardware.sram\_per\_sm\_bytes}$.
2. **Gate 2 — Multi-Regime Differential Numerical Equivalence (`KernelEquivalenceVerifier`)**: Tests the schedule's live execution against the high-precision reference across non-divisible shapes (`S = 95, 137, 173`), extreme `±12` logit spikes (testing overflow/underflow safety), zero-variance (`scale == 0`) quantization groups, `DivMerge` token weights, streaming append, backward gradients, and *The Integer Alibi* random linear projection Top-1 argmax parity (`min_argmax_match_rate == 1.0`).

Any candidate failing Gate 1 or Gate 2 receives **hard reward `0.0`** and is marked rejected. Passing candidates receive reward $R(s)$ (analytical Roofline speedup or live measured throughput) and backpropagate through the optimization tree via UCB1:

$$\text{UCB1}(u) = \bar{R}(u) + c_{\text{exp}} \sqrt{\frac{\ln N_{\text{parent}}}{N_u}}$$

expanding single-axis schedule mutations (`block_n`, `split_kv`, `num_warps`, `num_stages`, `use_dot_fma_fusion`) with deduplication by canonical `schedule_id()`.

---

## 4. Verified Experimental Results (`benchmarks/results/kernel_codesign_local.json`)

All results below are locally measured and reproducible via `antares-lab bench-kernels --config configs/kernel_codesign_local.yaml` (`PyTorch 2.15.0`, `MPS Backend`, `float32`, `seed=42`, total runtime `3.93 s`).

<p align="center">
  <img src="../kernel_codesign_frontier.png" alt="Antares Lab v0.7 AI-Driven HW/SW Co-Design: Zero-Materialization Scratchpad, H100/B200 Roofline Scaling, Arbor UCB1 Search, and Differential Equivalence Gate" width="100%" />
</p>

### 4.1 Suite A · Zero-Materialization `Sink-KIVI` Decode (`S = 4,096`, `B = 2, H_q = 16, H_kv = 4, D = 64, G = 32`)

| Precision | Variant | `BN` | `Split-KV` | Dot-FMA | `DivMerge` | Peak Scratch (KB) | Scratch Cut ↑ | Max Abs Err ↓ | Rel L2 ↓ | Cos Sim ↑ | Top-1 Match ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8-bit | Unfused Materialize + SDPA | 4096 | 1 | No | No | 16,384.0 | 1.00× | 0.00e+00 | 0.00e+00 | 1.0000000 | 100.0% |
| 8-bit | Fused Tiled (`BN=32`) | 32 | 1 | No | No | **128.0** | **128.00×** | 4.47e-08 | 4.51e-07 | 0.9999999 | 100.0% |
| 8-bit | Fused Tiled + Dot-FMA (`BN=256`) | 256 | 1 | Yes | No | 576.0 | 28.44× | 3.35e-08 | 4.86e-07 | 0.9999999 | 100.0% |
| 4-bit | Unfused Materialize + SDPA | 4096 | 1 | No | No | 16,384.0 | 1.00× | 0.00e+00 | 0.00e+00 | 1.0000000 | 100.0% |
| **4-bit** | **Fused Tiled (`BN=32`)** | **32** | **1** | **No** | **No** | **128.0** | **128.00×** | **3.73e-08** | **5.05e-07** | **0.9999999** | **100.0%** |
| 4-bit | Fused Tiled + Dot-FMA (`BN=64`) | 64 | 1 | Yes | No | 192.0 | 85.33× | 5.22e-08 | 5.75e-07 | 0.9999998 | 100.0% |
| 4-bit | Fused Split-KV=4 + FMA (`BN=128`) | 128 | 4 | Yes | No | 320.0 | 51.20× | 4.47e-08 | 6.38e-07 | 0.9999999 | 100.0% |
| 4-bit | Fused Tiled + Dot-FMA (`BN=256`) | 256 | 1 | Yes | No | 576.0 | 28.44× | 4.47e-08 | 5.37e-07 | 0.9999999 | 100.0% |
| **4-bit** | **Fused + `DivMerge` Weights (`BN=64, SKV=4`)** | **64** | **4** | **Yes** | **Yes** | **192.0** | **85.33×** | **5.59e-08** | **7.28e-07** | **0.9999999** | **100.0%** |
| 2-bit | Fused Tiled (`BN=32`) | 32 | 1 | No | No | **128.0** | **128.00×** | 5.22e-08 | 4.42e-07 | 0.9999999 | 100.0% |
| 2-bit | Fused + `DivMerge` Weights (`BN=64, SKV=4`) | 64 | 4 | Yes | Yes | 192.0 | 85.33× | 1.04e-07 | 6.90e-07 | 0.9999999 | 100.0% |

> **Honest Local Latency Note**: Across the full `S = 512..4096` sweep, worst fused error is **`1.49e-07`**, minimum cosine is **`0.9999998`**, and Top-1 match is **`100.0%`**. In eager Python-loop PyTorch on local MPS, launching per-tile kernels (`BN = 256`) achieves `0.68×` of unfused C++ SDPA due to Python kernel-dispatch overhead (as expected for a reference emulator); realizing the full wall-clock speedup requires compiling the synthesized `@triton.jit` single-launch GPU kernel on CUDA (`Suite D` / `benchmarks/cloud_gpu/run_kernel_codesign_h100.sh`).

### 4.2 Suite B · Differential Numerical Equivalence (`29/29 PASS`) & Adversarial Fault Gate (`4/4` Rejected)

| Verification Regime | Status | Cases | Worst Fwd Max Abs ↓ | Worst Rel L2 ↓ | Min Cos ↑ | Top-1 Match ↑ | Worst Bwd Grad Err ↓ | FP32 Limit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Online SDPA Fwd+Bwd (`SKV=4`) | **PASS** | 4/4 | 9.36e-06 | 8.06e-06 | 0.9999998 | 100.0% | 2.67e-05 | 1.0e-04 |
| `Sink-KIVI` 8-bit Fwd+`dQ` | **PASS** | 5/5 | 4.77e-07 | 8.12e-07 | 0.9999998 | 100.0% | 1.91e-06 | 1.0e-04 |
| `Sink-KIVI` 4-bit + Dot-FMA | **PASS** | 5/5 | 1.19e-06 | 8.12e-07 | 0.9999999 | 100.0% | 4.29e-06 | 1.0e-04 |
| `Sink-KIVI` 2-bit + Dot-FMA | **PASS** | 5/5 | 2.98e-07 | 7.98e-07 | 0.9999999 | 100.0% | 4.77e-06 | 1.0e-04 |
| Accelerator Backend 4/2-bit | **PASS** | 10/10 | 2.38e-07 | 7.61e-07 | 0.9999998 | 100.0% | 2.86e-06 | 1.0e-04 |

#### Injected Adversarial & Reward-Hacking Fault Audit (`4/4 = 100%` Rejected)

| Fault ID | Injected Failure Mode | Blocking Gate | Status | Diagnostic Caught |
| :--- | :--- | :--- | :---: | :--- |
| `fault_unmasked_load` | Unmasked `tl.load` OOB memory hazard | `triton_ast_linter` | **REJECTED** | Line 5: unmasked `tl.load` (must specify `mask=`) |
| `fault_host_sync_call` | Host `torch.*` / `.item()` sync inside `@triton.jit` | `triton_ast_linter` | **REJECTED** | Forbidden `.item()` host sync in GPU kernel |
| `fault_sram_overflow` | Oversized tile (`543 KB`) exceeding A100 `164 KB` SRAM | `hardware_legality_linter` | **REJECTED** | `543,232 B > 167,936 B` A100 SRAM limit |
| `fault_dropped_token_weights` | Subtle reward hack silently dropping `DivMerge` weights | `differential_equivalence_verifier` | **REJECTED** | `b4_gqa_non_divisible_mid_weights: max_abs=1.40e-01` |

### 4.3 Suite C · Analytical Roofline & Verifier-Gated Arbor UCB1 Search (`S = 16,384`, `B = 2, H_q = 32, H_kv = 4, D = 64`)

| Target GPU | Precision | Root (`SKV=1`) | Random Best (18 steps) | **Arbor UCB1 Best (18 steps)** | HBM Traffic Cut ↑ | SM Wave Eff ↑ | Winning Schedule (`BN`, `SKV`, `FMA`) | Emitted Triton Loads |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H100 SXM` | 4-bit | 6.91× | 28.45× | **28.45×** (`10.41 μs` vs `296.2 μs`) | **6.99×** | **97.0%** | `BN=32, SKV=16, FMA=0` | `11/11` masked (`0` unmasked) |
| **`H100 SXM`** | **2-bit** | 10.29× | 29.54× | **30.76×** (`9.12 μs` vs `280.6 μs`) | **10.63×** | **97.0%** | `BN=32, SKV=16, FMA=1` | `11/11` masked (`0` unmasked) |
| `B200 SXM` | 4-bit | 6.41× | 14.89× | **14.89×** (`8.60 μs` vs `128.1 μs`) | **6.99×** | **86.5%** | `BN=64, SKV=16, FMA=0` | `11/11` masked (`0` unmasked) |
| **`B200 SXM`** | **2-bit** | 9.04× | 13.63× | **15.20×** (`8.00 μs` vs `121.6 μs`) | **10.63×** | **86.5%** | `BN=64, SKV=16, FMA=0` | `11/11` masked (`0` unmasked) |

> **Hardware Co-Design Insight**: Why does `H100 SXM` achieve a higher relative speedup (`30.76×`) than `B200 SXM` (`15.20×`) even though `B200` has lower absolute latency (`8.00 μs` vs `9.12 μs`)? Because `B200`'s `8,000 GB/s` HBM3e bandwidth makes the memory phase so fast (`~1.0 μs` at `SKV=16`) that the fixed `7.0 μs` two-kernel launch overhead (`decode + split-reduce`) becomes the dominant bottleneck! This directly motivates persistent single-launch / CUDA-Graph fused kernels on Blackwell-class accelerators.

---

## 5. Honest Scope Boundaries, Cloud GPU Scaling & Outlook to Sprint 6 (`v0.8`)

### 5.1 Verified Locally vs. Cloud-Only Execution
- **Verified Locally (`280+` `-W error` tests + `benchmarks/results/kernel_codesign_local.json`)**: Zero-materialization `Sink-KIVI` streaming decode (`0` `materialize()` calls, `128.0×` scratchpad cut), FlashAttention-2 recomputation backward (`dQ/dK/dV`), algebraic Dot-FMA fusion, `DivMerge` proportional-attention co-design, deterministic Triton AST + SRAM linter (`4/4` adversarial rejection), `29/29` differential numerical equivalence + Top-1 argmax parity across CPU and local accelerators, and Arbor UCB1 search over analytical `A100`/`H100`/`B200` rooflines.
- **Requires Provisioned CUDA + Triton Host (`Suite D`)**: Live JIT compilation of the synthesized `@triton.jit` kernels and `triton.testing.do_bench` real HBM bandwidth measurement execute only when `torch.cuda.is_available()` and `triton` is installed; on non-CUDA hosts, Suite D honestly reports `status: "skipped_no_triton_cuda"` with zero simulated CUDA latency claims.

### 5.2 Plug-and-Play H100 / B200 Cloud GPU Reproduction (`<= $15/run`, Zero Auto-Spend)
To compile and benchmark the synthesized Triton kernels at 7B/70B-class GQA scale (`B = 4, H_q = 32, H_kv = 4, D = 128, FP16, S = 16,384`):

```bash
bash benchmarks/cloud_gpu/run_kernel_codesign_h100.sh
# Config: configs/kernel_codesign_cuda.yaml | Est. runtime: 5-10 min
# Est. cost: $0.35-$0.75 on 1x H100 80GB SXM | $0.50-$1.10 on 1x B200 SXM (zero auto-spend)
```

### 5.3 Bridge to Sprint 6 (`v0.8`): Formal/Property Verification × Coding Agent Reliability
Our Dual-Gate kernel verification architecture exposes a universal principle echoed by late-2026 systems research (*LARK*, *VeriBench*, *Vero*, *µSmith*): **test-only agent loops are vulnerable to silent reward hacking unless backed by structural invariants, adversarial fault injection, and formal/property oracles**. Sprint 6 (`v0.8`) generalizes this verification discipline from GPU kernels to **end-to-end coding agent reliability benchmarks** — evaluating long-horizon failure recovery, anti-assertion-deletion / anti-`sorry` integrity, sandbox boundary compliance, and property-based contract verification across open-weight and frontier models.
