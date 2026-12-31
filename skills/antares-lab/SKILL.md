---
name: antares-lab
description: >-
  Run and inspect local PyTorch inference optimization benchmarks, memory/bandwidth estimates,
  and ablations with Antares Lab: AI-driven HW/SW fused Sink-KIVI kernel synthesis, Triton AST
  linting, differential equivalence verification, and Arbor UCB1 search, Sink-KIVI asymmetric
  2/4/8-bit KV-cache quantization, three-branch Native Sparse Attention (NSA), DivMerge VLM
  vision token pruning and progressive scheduling, Layer-Skip self-speculative decoding with
  neural PRM test-time scaling (SpecTTS), Loop Transformer gated depth and hybrid KV analysis,
  and RQ-VAE + CSR/Bitset Prefix-Trie + ETEGRec + GRPO generative recommendation agents. Use
  for LLM/VLM optimization diagnostics, fused kernel synthesis/roofline checks, KV-cache
  compression, sparse attention NIAH/scaling checks, speculative decoding verification, or
  local CUDA/MPS/CPU benchmarking (推理优化基准/融合算子合成/KV 量化/稀疏注意力/视觉 Token 剪枝/自投机解码评测/生成式推荐智能体).
license: MIT
---

# Antares Lab

Use this skill when diagnosing, estimating, or benchmarking LLM/VLM inference optimizations, test-time compute scaling, RL post-training (`GRPO`), or generative recommendation agents with `antares-lab`.

## Operating Rules & Guardrails

- **Hardware-neutral PyTorch execution**: Every benchmark and Python API resolves accelerators automatically in `CUDA -> MPS -> CPU` order via `antares_lab.core.resolve_device` or `--device auto|cuda|mps|cpu`. Never assume a single hardware vendor or specific machine.
- **Zero automatic cloud GPU spend**: All core suites and tests run locally. The shell recipes under `benchmarks/cloud_gpu/` never call cloud provisioning APIs or incur spend automatically; treat them strictly as manual templates for a user-provisioned CUDA host and never launch or bill remote compute automatically.
- **Preserve tracked artifacts during exploration**: The shipped YAML configs in `configs/` write JSON and PNG outputs into `benchmarks/results/` and `docs/`. When running ad-hoc checks inside a repository checkout, pass `--root-dir <temp-dir>` (and `--no-plots` when charts are unnecessary) unless the user explicitly asks to regenerate tracked artifacts.

## Environment Setup & Device Inspection

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Verify resolved PyTorch backend (CUDA -> MPS -> CPU) and runtime metadata
antares-lab info
antares-lab info --device cpu
```

For HuggingFace vision-tower hook integration, install optional `hf` extras: `uv pip install -e ".[hf]"`.

## CLI Subcommands & Benchmark Routing

All `antares-lab bench*` subcommands accept `--config <path>`, `--device <auto|cuda|mps|cpu>`, `--no-plots`, and `--root-dir <dir>`.

| Goal / Optimization Area | CLI Command | Default Local Config | CUDA Config | Standalone Script |
| :--- | :--- | :--- | :--- | :--- |
| Device & PyTorch probe | `antares-lab info` | — | — | — |
| AI-driven HW/SW fused `Sink-KIVI` kernel co-design, equivalence gate & Arbor search (`v0.7`) | `antares-lab bench-kernels` | `configs/kernel_codesign_local.yaml` | `configs/kernel_codesign_cuda.yaml` | `benchmarks/bench_kernel_codesign.py` |
| VLM vision token pruning & `DivMerge` Pareto + retention map | `antares-lab bench` | `configs/local_mps.yaml` | `configs/cuda_a100_7b.yaml` | `benchmarks/bench_vision_pruning.py` |
| Dynamic multi-slice VLM budgeting & cross-layer progressive pruning x `Sink-KIVI` (`v0.6`) | `antares-lab bench-vlm-dynamic` | `configs/dynamic_progressive_local.yaml` | `configs/dynamic_progressive_cuda.yaml` | `benchmarks/bench_dynamic_progressive_pruning.py` |
| `Sink-KIVI` 2/4/8-bit KV quantization & `DivMerge x Sink-KIVI` frontier | `antares-lab bench-kv` | `configs/kv_quant_local.yaml` | — | `benchmarks/bench_kv_quant.py` |
| Three-branch `NSA` decode scaling, NIAH & `NSA x Sink-KIVI` co-design | `antares-lab bench-sparse` | `configs/sparse_attn_local.yaml` | `configs/sparse_attn_cuda.yaml` | `benchmarks/bench_sparse_attention.py` |
| Layer-Skip self-speculative decoding x Neural PRM test-time scaling (`SpecTTS`) | `antares-lab bench-spec-tts` | `configs/spec_tts_local.yaml` | `configs/spec_tts_cuda.yaml` | `benchmarks/bench_spec_tts.py` |
| Loop Transformer progressive gating, hybrid cross-loop KV & loop self-speculation | `antares-lab bench-loop` | `configs/glm54_loop_local.yaml` | `configs/glm54_loop_cuda.yaml` | `benchmarks/bench_loop_transformer.py` |
| End-to-end generative rec-agent (`RQ-VAE -> SFT -> Prefix-Trie -> GRPO -> Agent`) | `antares-lab bench-rec` | `configs/rec_agent_local.yaml` | `configs/rec_agent_cuda.yaml` | `benchmarks/bench_rec_agent.py` |
| 1M-SID CSR/Bitset Trie x long-history `Sink-KIVI` serving x `ETEGRec` alignment | `antares-lab bench-rec-scale` | `configs/rec_agent_scale_local.yaml` | `configs/rec_agent_scale_cuda.yaml` | `benchmarks/bench_rec_agent_scale.py` |

Note on standalone scripts: all scripts under `benchmarks/bench_*.py` accept `--config`, `--device`, and `--no-plots`; `benchmarks/bench_loop_transformer.py` and `benchmarks/bench_kernel_codesign.py` also accept `--root-dir`. Prefer the `antares-lab` CLI subcommands for uniform `--root-dir` support.

### Safe Ad-Hoc Benchmark Pattern

```bash
# Example: run NSA scaling & Sink-KIVI co-design into a scratch directory without overwriting repo files
antares-lab bench-sparse \
  --config configs/sparse_attn_local.yaml \
  --device auto \
  --no-plots \
  --root-dir /tmp/antares-lab-run
```

Precomputed local reference outputs live in `benchmarks/results/`:
`kernel_codesign_local.json`, `vision_pruning_local.json`, `dynamic_progressive_local.json`, `kv_quant_local.json`, `sparse_attn_local.json`, `spec_tts_local.json`, `glm54_loop_local.json`, `rec_agent_local.json`, and `rec_agent_scale_local.json`.

## Grounded Python APIs by Track

All top-level symbols below are importable from `antares_lab` or their respective subpackage.

### 1. Core Infrastructure (`antares_lab.core`)
- `resolve_device`, `collect_device_info`, `seed_everything`, `profile_callable`, `BenchmarkRecord`, `BenchmarkReport`.
- Subpackage helpers: `synchronize_device`, `get_memory_stats_mb`, `reset_peak_memory_stats`, `is_mps_available`.

### 2. KV-Cache Quantization (`antares_lab.generative.kv_quant`)
- `AsymmetricKVQuantizer`, `KVQuantConfig`, `QuantizedKVCache`, `QuantizedKVBlock`, `QuantizedTensor`, `build_kv_quantizer`, `decode_attention_with_kv_cache`.
- Valid `KV_QUANT_PRESETS` names for `build_kv_quantizer(name)`:
  `fp16_baseline`, `naive_token_int4`, `naive_token_int2`, `kivi_int4`, `kivi_int2`, `sink_kivi_int4`, `sink_kivi_int2`.
- Use `QuantizedKVCache` to measure real `uint8` bit-packed KV memory, effective bits, and attention fidelity (cosine similarity, relative L2, attention KL) with FP16 attention-sink and recent-window protection.

### 3. Native Sparse Attention (`antares_lab.generative.sparse_attention`)
- `NativeSparseAttention`, `NSACoreAttention`, `NSAConfig`, `NSAOutput`, `NSASparsityStats`, `TokenCompressor`, `BranchGateMLP`, `build_sparse_attention`.
- Valid `NSA_PRESETS` names for `build_sparse_attention(name, ...)`: `nsa`, `nsa_compact`, `nsa_shared_kv`.
- Functional ops & estimators: `dense_causal_sdpa`, `sliding_window_attention`, `block_topk_attention`, `selected_block_attention`, `compute_nsa_sparsity_stats`.
- Align `Sink-KIVI` `group_size` with NSA `select_block_size` (`G = l'`) to evaluate joint active-token sparsity x quantized KV storage bandwidth reduction.

### 4. VLM Vision Token Pruning & Progressive Scheduling (`antares_lab.generative.vision_token_pruning`)
- Core pruners, hooks, dynamic multi-slice budgeting & cross-layer progressive scheduling (all top-level exports in `v0.6`):
  `DivMergePruner`, `UniformStridePruner`, `NormSaliencyPruner`, `AttentionSaliencyPruner`, `BaseVisionTokenPruner`, `build_pruner`, `TokenBudget`, `PruningOutput`, `HuggingFaceVisionPrunerHook`, `VisualSliceSpec`, `DynamicBudgetConfig`, `SliceComplexityMetrics`, `BudgetAllocationResult`, `EntropyDynamicBudgetAllocator`, `MultiSliceVisionPruner`, `MultiSlicePruningOutput`, `MultiSliceVisualWorkload`, `plan_dynamic_image_slices`, `compute_native_resolution_grid`, `waterfill_integer_allocation`, `generate_multi_image_workload`, `ProgressiveStageSpec`, `ProgressiveScheduleConfig`, `ProgressivePrefillBlock`, `ProgressiveVLMPrefillStack`, `ProgressivePrefillOutput`, `LayerPruningTrace`, `build_progressive_schedule`.
- Valid `STRATEGY_REGISTRY` names: `uniform_stride`, `norm_saliency`, `attention_saliency`, `div_merge`.
- Workload & memory helpers (from `antares_lab.generative.vision_token_pruning`): `estimate_kv_cache_mb`, `evaluate_representation_fidelity`, `VLMPrefillStack`, `generate_structured_visual_scene`.

### 5. Self-Speculative Decoding & Loop Transformer (`antares_lab.generative.speculative`)
- Layer-Skip Self-Speculative Decoding (zero auxiliary model):
  `LayerSkipCausalLM`, `LayerSkipSpecConfig`, `SelfSpeculativeDecoder`, `SpeculativeDecodeConfig`, `SpeculativeKVCache`, `SpeculativeGenerationResult`, `SpeculativeStats`, `DraftMode`.
- Exact lossless rejection-sampling verification utilities:
  `verify_draft_tokens`, `exact_speculative_marginal_distribution`, `expected_acceptance_rate`, `residual_distribution`, `logits_to_probs`, `sample_from_probs`.
- Loop Transformer analysis (progressive residual gating, hybrid cross-loop sliding-window KV, loop-depth self-speculation):
  `LoopTransformerCausalLM`, `LoopTransformerConfig`, `LoopGQABlock`, `ProgressiveLoopGate`, `LoopKVCache`, `LoopKVCacheMode`, `LoopDraftMode`, `LoopSelfSpeculativeDecoder`, `analyze_glm54_scale_profile`.

### 6. Decision, GRPO RL & PRM Test-Time Scaling (`antares_lab.decision`)
- Critic-free RL post-training: `GRPOOptimizer`, `GRPOConfig`, `TrajectoryBatch`, `PolicyOptimizer`, `PolicyUpdateMetrics`, `compute_group_relative_advantages`, `compute_kl_k3_penalty`, `grpo_clipped_surrogate_loss`.
- Neural PRM test-time compute scaling: `ProcessRewardScorer`, `CandidateTrajectory`, `ReasoningStep`, `ProblemRollouts`, `ScalingDecision`, `ScalingCurvePoint`, `aggregate_step_rewards`, `aggregate_step_rewards_tensor`, `score_candidate`, `majority_vote`, `best_of_n`, `weighted_majority_vote`, `prm_beam_select`, `allocate_compute_optimal_budget`, `compute_pass_at_k`, `evaluate_tts_scaling_curve`.

### 7. Generative Recommendation Agent (`antares_lab.rec_agent`)
- Semantic IDs & constrained decoding: `RQVAE`, `RQVAEConfig`, `SemanticIDIndex`, `SemanticIDTrie`, `CompressedSemanticIDTrie`, `CompressedTrieStats`, `CatalogBitset`, `estimate_pointer_trie_bytes`.
- Joint alignment & long-history quantized serving: `ETEGRecJointTrainer`, `ETEGRecConfig`, `ETEGRecTrainConfig`, `JointAlignmentLoss`, `RecTransformerKVCache`, `prefill_rec_kv_cache`, `kv_cached_decode_step`, `kv_cached_constrained_beam_search`, `resolve_rec_quantizer`.
- End-to-end model, agent, and datasets: `GenerativeRecTransformer`, `GenerativeRecAgent`, `UserPreferenceMemory`, `IntentPlanner`, `CatalogToolRegistry`, `StructuredRecBenchmark`, `MovieLensAdapter`, `AmazonReviewsAdapter`.

### 8. AI-Driven HW/SW Kernel Co-Design (`antares_lab.kernels`)
- Hardware profiles, schedule IR & roofline (all top-level exports in `v0.7`):
  `HardwareProfile`, `HardwarePresetName`, `HARDWARE_PROFILES`, `get_hardware_profile`, `FusedAttentionSchedule`, `RooflineEstimate`, `estimate_fused_attention_roofline`.
- Zero-materialization tiled kernels & Triton codegen/linting:
  `fused_online_sdpa`, `fused_sink_kivi_decode_attention`, `FusedDecodeTelemetry`, `synthesize_triton_sink_kivi_kernel`, `lint_triton_kernel_source`, `SynthesizedKernel`, `TritonLintReport`, `KernelBackendRegistry`, `build_default_kernel_registry`, `is_triton_cuda_available`.
- Differential numerical equivalence & Arbor UCB1 search:
  `KernelEquivalenceVerifier`, `EquivalenceTolerances`, `EquivalenceCaseResult`, `EquivalenceReport`, `compare_tensor_equivalence`, `ArborKernelSearchOptimizer`, `ArborSearchResult`, `SearchNodeRecord`.

## Architecture Docs & Cloud GPU Templates

- Bilingual architecture RFCs and reports live in `docs/architecture/`:
  - `hw-sw-kernel-codesign.md` / `.zh-CN.md`
  - `dynamic-progressive-vlm-pruning.md` / `.zh-CN.md`
  - `self-speculative-tts.md` / `.zh-CN.md`
  - `native-sparse-attention.md` / `.zh-CN.md`
  - `generative-rec-agent.md` / `.zh-CN.md`
  - `glm54-loop-transformer-48h-report.md` / `.zh-CN.md`
- Manual-only CUDA recipes live in `benchmarks/cloud_gpu/` (`run_kernel_codesign_h100.sh`, `run_dynamic_progressive_h100.sh`, `run_spec_tts_h100.sh`, `run_rec_agent_scale_h100.sh`, `run_glm54_loop_h100.sh`; see `benchmarks/cloud_gpu/README.md`). Never invoke them unless the user is already on their own provisioned CUDA host and explicitly asks to run them.

## Verification & Quality Gates

Before concluding changes or reporting benchmark code edits, run:

```bash
ruff check .
ruff format --check .
pytest -v -W error
```
