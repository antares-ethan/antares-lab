"""Tests for YAML configs, CLI entrypoint, and end-to-end mini benchmark smoke run."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml

import antares_lab
from antares_lab.cli import main as cli_main
from antares_lab.generative.vision_token_pruning.benchmark import load_yaml_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_shipped_yaml_configs_are_valid() -> None:
    for rel in ("configs/local_mps.yaml", "configs/cuda_a100_7b.yaml"):
        cfg = load_yaml_config(REPO_ROOT / rel)
        assert "suite_name" in cfg
        assert "hardware" in cfg
        assert "model" in cfg
        assert "workload" in cfg
        assert "strategies" in cfg
        assert set(cfg["strategies"]) == {
            "uniform_stride",
            "norm_saliency",
            "attention_saliency",
            "div_merge",
        }
        assert cfg["workload"]["keep_ratios"] == [1.0, 0.75, 0.5, 0.25]

    kv_cfg = load_yaml_config(REPO_ROOT / "configs/kv_quant_local.yaml")
    assert kv_cfg["suite_name"] == "kv_quant_local"
    assert "suite_a" in kv_cfg and "suite_b" in kv_cfg

    sparse_cfg = load_yaml_config(REPO_ROOT / "configs/sparse_attn_local.yaml")
    assert sparse_cfg["suite_name"] == "sparse_attn_local"
    assert "suite_a" in sparse_cfg and "suite_b" in sparse_cfg and "suite_c" in sparse_cfg
    assert sparse_cfg["suite_a"]["seq_lens"] == [1024, 2048, 4096]

    sparse_cuda_cfg = load_yaml_config(REPO_ROOT / "configs/sparse_attn_cuda.yaml")
    assert sparse_cuda_cfg["suite_name"] == "sparse_attn_cuda"
    assert sparse_cuda_cfg["hardware"]["device"] == "cuda"
    assert sparse_cuda_cfg["suite_a"]["seq_lens"] == [4096, 8192, 16384]
    assert sparse_cuda_cfg["suite_c"]["group_size"] == sparse_cuda_cfg["nsa"]["select_block_size"]

    for rec_rel in ("configs/rec_agent_local.yaml", "configs/rec_agent_cuda.yaml"):
        rec_cfg = load_yaml_config(REPO_ROOT / rec_rel)
        assert "suite_name" in rec_cfg
        assert "rq_vae" in rec_cfg and "grpo" in rec_cfg and "sft" in rec_cfg

    for scale_rel, expected_dev in (
        ("configs/rec_agent_scale_local.yaml", "auto"),
        ("configs/rec_agent_scale_cuda.yaml", "cuda"),
    ):
        scale_cfg = load_yaml_config(REPO_ROOT / scale_rel)
        assert scale_cfg["hardware"]["device"] == expected_dev
        assert "suite_a" in scale_cfg and "suite_b" in scale_cfg and "suite_c" in scale_cfg
        assert max(scale_cfg["suite_a"]["catalog_sizes"]) >= 1_000_000

    for spec_rel, expected_dev in (
        ("configs/spec_tts_local.yaml", "auto"),
        ("configs/spec_tts_cuda.yaml", "cuda"),
    ):
        spec_cfg = load_yaml_config(REPO_ROOT / spec_rel)
        assert spec_cfg["hardware"]["device"] == expected_dev
        assert "suite_a1" in spec_cfg and "suite_a2" in spec_cfg and "suite_b" in spec_cfg

    for loop_rel, expected_dev in (
        ("configs/glm54_loop_local.yaml", "auto"),
        ("configs/glm54_loop_cuda.yaml", "cuda"),
    ):
        loop_cfg = load_yaml_config(REPO_ROOT / loop_rel)
        assert loop_cfg["hardware"]["device"] == expected_dev
        assert (
            "suite_a" in loop_cfg
            and "suite_b" in loop_cfg
            and "suite_c1" in loop_cfg
            and "suite_c2" in loop_cfg
        )

    for vlm_rel, expected_dev in (
        ("configs/dynamic_progressive_local.yaml", "auto"),
        ("configs/dynamic_progressive_cuda.yaml", "cuda"),
    ):
        vlm_cfg = load_yaml_config(REPO_ROOT / vlm_rel)
        assert vlm_cfg["hardware"]["device"] == expected_dev
        assert (
            "tiling_probe" in vlm_cfg
            and "workload" in vlm_cfg
            and "suite_a" in vlm_cfg
            and "suite_b" in vlm_cfg
            and "suite_c" in vlm_cfg
        )

    for kern_rel, expected_dev in (
        ("configs/kernel_codesign_local.yaml", "auto"),
        ("configs/kernel_codesign_cuda.yaml", "cuda"),
    ):
        kern_cfg = load_yaml_config(REPO_ROOT / kern_rel)
        assert kern_cfg["hardware"]["device"] == expected_dev
        assert "suite_a" in kern_cfg and "suite_c" in kern_cfg and "suite_d" in kern_cfg


def test_cli_info_command(capsys: object) -> None:
    code = cli_main(["info", "--device", "cpu"])
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["device"] == "cpu"
    assert "torch_version" in payload


def test_cli_bench_smoke_cpu_with_plots(tmp_path: Path) -> None:
    mini_cfg = {
        "suite_name": "smoke_cpu",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "model": {
            "num_layers": 1,
            "hidden_dim": 64,
            "num_heads": 4,
            "num_kv_heads": 2,
            "mlp_ratio": 2.0,
        },
        "workload": {
            "batch_size": 1,
            "grid_sizes": [8],
            "num_probe_queries": 8,
            "keep_ratios": [1.0, 0.5, 0.25],
        },
        "strategies": ["uniform_stride", "norm_saliency", "attention_saliency", "div_merge"],
        "profiling": {"warmup_runs": 1, "timed_runs": 2},
        "outputs": {
            "json_path": "out/results.json",
            "pareto_chart_path": "out/pareto.png",
            "retention_map_path": "out/retention.png",
            "retention_grid_size": 8,
            "retention_keep_ratio": 0.5,
        },
    }
    cfg_path = tmp_path / "mini.yaml"
    cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    code = cli_main(
        [
            "bench",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--root-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    json_out = tmp_path / "out" / "results.json"
    pareto_out = tmp_path / "out" / "pareto.png"
    retention_out = tmp_path / "out" / "retention.png"
    assert json_out.exists()
    assert pareto_out.exists() and pareto_out.stat().st_size > 10_000
    assert retention_out.exists() and retention_out.stat().st_size > 10_000

    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed["records"]) == 4 * 3


def test_top_level_v07_exports_and_version() -> None:
    assert antares_lab.__version__ == "0.7.0"
    required = {
        "HARDWARE_PROFILES",
        "NSA_PRESETS",
        "BranchGateMLP",
        "NSAConfig",
        "NSACoreAttention",
        "NSAOutput",
        "NSASparsityStats",
        "NativeSparseAttention",
        "TokenCompressor",
        "block_topk_attention",
        "build_sparse_attention",
        "compute_nsa_sparsity_stats",
        "dense_causal_sdpa",
        "selected_block_attention",
        "sliding_window_attention",
        "CatalogBitset",
        "CompressedSemanticIDTrie",
        "CompressedTrieStats",
        "ETEGRecArtifacts",
        "ETEGRecConfig",
        "ETEGRecJointTrainer",
        "ETEGRecRoundLog",
        "ETEGRecTrainConfig",
        "JointAlignmentLoss",
        "JointAlignmentOutput",
        "KVDecodeTelemetry",
        "RecTransformerKVCache",
        "SemanticTrieProtocol",
        "estimate_pointer_trie_bytes",
        "kv_cached_constrained_beam_search",
        "kv_cached_decode_step",
        "prefill_rec_kv_cache",
        "resolve_rec_quantizer",
        # v0.5 SpecTTS exports
        "CausalGQABlock",
        "DraftMode",
        "LayerSkipCausalLM",
        "LayerSkipSpecConfig",
        "RMSNorm",
        "SelfSpeculativeDecoder",
        "SpeculativeDecodeConfig",
        "SpeculativeGenerationResult",
        "SpeculativeKVCache",
        "SpeculativeStats",
        "VerificationStepResult",
        "exact_speculative_marginal_distribution",
        "expected_acceptance_rate",
        "logits_to_probs",
        "residual_distribution",
        "sample_from_probs",
        "verify_draft_tokens",
        "VALID_AGGREGATIONS",
        "VALID_STRATEGIES",
        "AggregationMode",
        "CandidateTrajectory",
        "ProblemRollouts",
        "ProcessRewardScorer",
        "ReasoningStep",
        "ScalingCurvePoint",
        "ScalingDecision",
        "SelectionStrategy",
        "aggregate_step_rewards",
        "aggregate_step_rewards_tensor",
        "allocate_compute_optimal_budget",
        "best_of_n",
        "compute_pass_at_k",
        "evaluate_tts_scaling_curve",
        "majority_vote",
        "prm_beam_select",
        "score_candidate",
        "weighted_majority_vote",
        # v0.6 Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Pruning exports
        "BudgetAllocationResult",
        "DecayCurve",
        "DynamicBudgetConfig",
        "EntropyDynamicBudgetAllocator",
        "LayerPruningTrace",
        "MultiSlicePruningOutput",
        "MultiSliceVisionPruner",
        "MultiSliceVisualWorkload",
        "ProgressivePrefillBlock",
        "ProgressivePrefillOutput",
        "ProgressiveScheduleConfig",
        "ProgressiveStageSpec",
        "ProgressiveVLMPrefillStack",
        "SchedulePreset",
        "SliceComplexityMetrics",
        "VisualSliceSpec",
        "build_progressive_schedule",
        "compute_native_resolution_grid",
        "generate_multi_image_workload",
        "plan_dynamic_image_slices",
        "waterfill_integer_allocation",
        # v0.7 AI-Driven HW/SW Kernel Co-Design exports
        "ArborKernelSearchOptimizer",
        "ArborSearchResult",
        "EquivalenceCaseResult",
        "EquivalenceReport",
        "EquivalenceTolerances",
        "FusedAttentionSchedule",
        "FusedDecodeTelemetry",
        "HardwarePresetName",
        "HardwareProfile",
        "KernelBackendRegistry",
        "KernelEquivalenceVerifier",
        "RooflineEstimate",
        "SearchNodeRecord",
        "SynthesizedKernel",
        "TritonLintReport",
        "build_default_kernel_registry",
        "compare_tensor_equivalence",
        "estimate_fused_attention_roofline",
        "fused_online_sdpa",
        "fused_sink_kivi_decode_attention",
        "get_hardware_profile",
        "is_triton_cuda_available",
        "lint_triton_kernel_source",
        "synthesize_triton_sink_kivi_kernel",
    }
    assert required.issubset(set(antares_lab.__all__))
    layer = antares_lab.build_sparse_attention(
        "nsa_compact", hidden_dim=64, num_heads=4, num_kv_heads=2
    )
    x = torch.randn(1, 48, 64)
    out = layer(x, return_details=True)
    assert out.output.shape == x.shape
    assert out.sparsity_stats is not None

    bitset = antares_lab.CatalogBitset.all_ones(128)
    assert bitset.count() == 128
    bitset.set_leaves([0, 7, 127], False)
    assert bitset.count() == 125

    spec_cfg = antares_lab.LayerSkipSpecConfig(
        vocab_size=32, hidden_dim=32, num_layers=4, num_heads=4, num_kv_heads=2, exit_layer=2
    )
    spec_model = antares_lab.LayerSkipCausalLM(spec_cfg).eval()
    decoder = antares_lab.SelfSpeculativeDecoder(spec_model)
    prompt = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    van = decoder.generate_vanilla(prompt, max_new_tokens=6, temperature=0.0)
    spec = decoder.generate_speculative(
        prompt, max_new_tokens=6, config=antares_lab.SpeculativeDecodeConfig(gamma=3)
    )
    assert torch.equal(van.generated_ids, spec.generated_ids)

    cands = [
        antares_lab.CandidateTrajectory(trajectory_id=0, answer="42", step_scores=(0.95, 0.90)),
        antares_lab.CandidateTrajectory(trajectory_id=1, answer="17", step_scores=(0.95, 0.05)),
    ]
    dec = antares_lab.weighted_majority_vote(cands, aggregation="min")
    assert dec.selected_answer == "42"
    budgets = antares_lab.allocate_compute_optimal_budget([0.1, 0.5, 0.9], total_budget=18)
    assert sum(budgets) == 18 and budgets[0] <= budgets[1] <= budgets[2]

    # v0.6 top-level smoke check
    tiles = antares_lab.plan_dynamic_image_slices([(560, 560), (1120, 1120)], tile_max_tokens=576)
    assert len(tiles) >= 2
    wl = antares_lab.generate_multi_image_workload(
        batch_size=1,
        hidden_dim=32,
        dense_grid=(6, 6),
        sparse_grid=(6, 6),
        compact_grid=(4, 4),
        num_probe_queries=4,
        seed=42,
    )
    alloc = antares_lab.EntropyDynamicBudgetAllocator().allocate(
        wl.tokens, wl.slices, total_budget=antares_lab.TokenBudget(keep_ratio=0.5)
    )
    assert sum(alloc.allocations) == alloc.total_allocated_tokens
    sched = antares_lab.build_progressive_schedule(
        num_layers=4, final_keep_ratio=0.5, preset="hybrid_dynamic_pyramid"
    )
    vlm_stack = antares_lab.ProgressiveVLMPrefillStack(
        num_layers=4, hidden_dim=32, num_heads=4, mlp_ratio=2.0
    ).eval()
    vlm_out = vlm_stack(
        wl.tokens,
        text_prefix=torch.randn(1, 4, 32),
        text_suffix=torch.randn(1, 6, 32),
        schedule=sched,
        slices=wl.slices,
    )
    assert vlm_out.vision_states.shape[1] < wl.tokens.shape[1]

    # v0.7 top-level HW/SW kernel co-design smoke check
    sched_k = antares_lab.FusedAttentionSchedule(
        block_n=32, block_d=64, split_kv=4, use_dot_fma_fusion=True
    )
    rf = antares_lab.estimate_fused_attention_roofline(
        sched_k,
        batch_size=2,
        num_q_heads=32,
        num_kv_heads=4,
        q_len=1,
        seq_len=4096,
        head_dim=64,
        bits=4,
        hardware="h100_sxm",
    )
    assert rf.hbm_traffic_reduction > 5.0
    synth = antares_lab.synthesize_triton_sink_kivi_kernel(
        sched_k, bits=4, head_dim=64, group_size=32, hardware="h100_sxm"
    )
    assert synth.lint_report.passed and synth.lint_report.unmasked_loads == 0
    q_k = torch.randn(1, 4, 2, 32)
    k_k = torch.randn(1, 2, 16, 32)
    v_k = torch.randn(1, 2, 16, 32)
    o_k, lse_k = antares_lab.fused_online_sdpa(
        q_k,
        k_k,
        v_k,
        causal=True,
        schedule=antares_lab.FusedAttentionSchedule(block_n=16, block_d=32),
    )
    assert o_k.shape == q_k.shape and lse_k.shape == (1, 4, 2)


def test_cli_bench_kernels_smoke_cpu_with_plot(tmp_path: Path, capsys: object) -> None:
    mini_cfg = {
        "suite_name": "kernel_codesign_cli_smoke_cpu",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "suite_a": {
            "batch_size": 1,
            "num_q_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 32,
            "group_size": 16,
            "num_sink_tokens": 4,
            "recent_window": 16,
            "seq_lens": [128, 256],
            "bits_list": [4, 2],
            "reference_seq_len": 256,
            "warmup_runs": 1,
            "timed_runs": 1,
        },
        "suite_c": {
            "batch_size": 2,
            "num_q_heads": 32,
            "num_kv_heads": 4,
            "head_dim": 64,
            "group_size": 32,
            "roofline_seq_lens": [1024, 4096],
            "roofline_hardware": ["h100_sxm", "b200_sxm"],
            "arbor_hardware": ["h100_sxm", "b200_sxm"],
            "arbor_bits": [4, 2],
            "arbor_seq_len": 4096,
            "arbor_budget": 6,
        },
        "outputs": {
            "json_path": "out/kernel_codesign.json",
            "chart_path": "out/kernel_codesign.png",
        },
    }
    cfg_path = tmp_path / "mini_kernels.yaml"
    cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    code = cli_main(
        [
            "bench-kernels",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--root-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Suite A" in captured.out
    assert "Suite B" in captured.out
    assert "Suite C" in captured.out
    assert "Suite D" in captured.out

    json_out = tmp_path / "out" / "kernel_codesign.json"
    chart_out = tmp_path / "out" / "kernel_codesign.png"
    assert json_out.exists()
    assert chart_out.exists() and chart_out.stat().st_size > 15_000
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["suite_b_meta"]["all_regimes_passed"] is True
    assert parsed["suite_b_meta"]["adversarial_faults_rejected"] == 4


def test_cli_bench_vlm_dynamic_smoke_cpu_with_plot(tmp_path: Path, capsys: object) -> None:
    mini_cfg = {
        "suite_name": "dynamic_progressive_cli_smoke_cpu",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "tiling_probe": {
            "image_sizes_px": [[560, 560], [1120, 1120]],
            "tile_max_tokens": 576,
        },
        "workload": {
            "dense_grid": [6, 6],
            "sparse_grid": [6, 6],
            "compact_grid": [4, 4],
            "num_probe_queries": 4,
        },
        "suite_a": {
            "keep_ratios": [0.25, 0.50],
            "reference_keep_ratio": 0.50,
        },
        "suite_b": {
            "num_layers": 4,
            "hidden_dim": 32,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "num_prefix_tokens": 4,
            "num_suffix_tokens": 6,
            "final_keep_ratios": [0.25, 0.50],
            "horizon_ratio": 0.75,
            "warmup_runs": 1,
            "timed_runs": 1,
        },
        "suite_c": {
            "keep_ratios": [0.50, 0.25],
            "group_size": 8,
            "num_sink_tokens": 2,
            "recent_window": 8,
        },
        "outputs": {
            "json_path": "out/dynamic_progressive.json",
            "chart_path": "out/dynamic_progressive.png",
        },
    }
    cfg_path = tmp_path / "mini_vlm_dynamic.yaml"
    cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    code = cli_main(
        [
            "bench-vlm-dynamic",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--root-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Suite A" in captured.out
    assert "Suite B" in captured.out
    assert "Suite C" in captured.out

    json_out = tmp_path / "out" / "dynamic_progressive.json"
    chart_out = tmp_path / "out" / "dynamic_progressive.png"
    assert json_out.exists()
    assert chart_out.exists() and chart_out.stat().st_size > 10_000
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed["suite_a_sweep"]) == 2 * 5
    assert len(parsed["suite_b_progressive"]) == 1 + 2 * 4
    assert len(parsed["suite_c_codesign"]) == 8


def test_cli_bench_spec_tts_smoke_cpu_with_plot(tmp_path: Path, capsys: object) -> None:
    mini_cfg = {
        "suite_name": "spec_tts_cli_smoke_cpu",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "suite_a1": {
            "vocab_size": 32,
            "hidden_dim": 48,
            "num_layers": 4,
            "num_heads": 4,
            "num_kv_heads": 2,
            "exit_layers": [1, 2],
            "train_steps": 6,
            "num_train_seqs": 8,
            "num_eval_prompts": 2,
            "seq_len": 20,
            "prompt_len": 8,
            "gen_tokens": 8,
            "eval_gamma": 2,
            "lr": 0.003,
        },
        "suite_a2": {
            "vocab_size": 32,
            "hidden_dim": 48,
            "num_layers": 4,
            "num_heads": 4,
            "num_kv_heads": 2,
            "exit_layers": [1, 2],
            "gammas": [1, 2],
            "prompt_len": 8,
            "gen_tokens": 8,
            "warmup_runs": 1,
            "timed_runs": 1,
        },
        "suite_b": {
            "num_train_problems": 6,
            "num_test_problems": 12,
            "rollouts_per_problem": 4,
            "num_steps": 3,
            "prm_hidden_dim": 16,
            "prm_train_steps": 20,
            "budgets": [1, 2, 4],
            "compute_opt_avg_budgets": [2],
            "num_trials": 4,
        },
        "outputs": {
            "json_path": "out/spec_tts.json",
            "chart_path": "out/spec_tts.png",
        },
    }
    cfg_path = tmp_path / "mini_spec_tts.yaml"
    cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    code = cli_main(
        [
            "bench-spec-tts",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--root-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Suite A1" in captured.out
    assert "Suite A2" in captured.out
    assert "Suite B" in captured.out
    assert "Suite C" in captured.out

    json_out = tmp_path / "out" / "spec_tts.json"
    chart_out = tmp_path / "out" / "spec_tts.png"
    assert json_out.exists()
    assert chart_out.exists() and chart_out.stat().st_size > 10_000


def test_cli_bench_loop_smoke_cpu_with_plot(tmp_path: Path, capsys: object) -> None:
    mini_cfg = {
        "suite_name": "glm54_loop_smoke_cpu",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "suite_a": {
            "vocab_size": 32,
            "hidden_dim": 32,
            "num_open_layers": 2,
            "num_loop_layers": 2,
            "num_close_layers": 2,
            "max_loops": 3,
            "num_heads": 4,
            "num_kv_heads": 2,
            "batch_size": 2,
            "seq_len": 12,
            "weight_scales": [1.0, 2.5],
        },
        "suite_b": {
            "vocab_size": 32,
            "hidden_dim": 32,
            "num_open_layers": 2,
            "num_loop_layers": 2,
            "num_close_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "seq_len": 24,
            "window_sizes": [4, 8],
            "train_steps": 4,
            "lr": 0.003,
            "glm54_reference_window": 4096,
        },
        "suite_c1": {
            "vocab_size": 32,
            "hidden_dim": 32,
            "num_open_layers": 2,
            "num_loop_layers": 2,
            "num_close_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "loop_sliding_window": 8,
            "num_train_seqs": 6,
            "num_eval_prompts": 2,
            "seq_len": 18,
            "prompt_len": 6,
            "gen_tokens": 6,
            "eval_gamma": 2,
            "train_steps": 5,
            "lr": 0.003,
        },
        "suite_c2": {
            "vocab_size": 32,
            "hidden_dim": 48,
            "num_open_layers": 2,
            "num_loop_layers": 2,
            "num_close_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "loop_sliding_window": 8,
            "prompt_len": 8,
            "gen_tokens": 6,
            "gammas": [1, 2],
            "warmup_runs": 1,
            "timed_runs": 1,
        },
        "outputs": {
            "json_path": "out/glm54_loop.json",
            "chart_path": "out/glm54_loop.png",
        },
    }
    cfg_path = tmp_path / "mini_loop.yaml"
    cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    code = cli_main(
        [
            "bench-loop",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--root-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Suite B" in captured.out
    assert "Suite C1" in captured.out
    assert "Suite C2" in captured.out

    json_out = tmp_path / "out" / "glm54_loop.json"
    chart_out = tmp_path / "out" / "glm54_loop.png"
    assert json_out.exists()
    assert chart_out.exists() and chart_out.stat().st_size > 10_000


def test_cli_bench_rec_scale_smoke_cpu_with_plot(tmp_path: Path, capsys: object) -> None:
    mini_cfg = {
        "suite_name": "rec_scale_smoke_cpu",
        "seed": 42,
        "hardware": {"device": "cpu", "kv_dtype": "float32"},
        "dataset": {
            "num_items": 48,
            "num_categories": 4,
            "subclusters_per_category": 2,
            "embed_dim": 16,
            "cold_start_ratio": 0.2,
            "out_of_stock_ratio": 0.15,
            "num_train_sessions": 40,
            "num_val_sessions": 8,
            "num_test_sessions": 12,
            "history_len": 4,
            "max_relevant_items": 6,
        },
        "suite_a": {
            "codebook_size": 16,
            "max_disambig_size": 8,
            "catalog_sizes": [64, 128],
            "pointer_max_items": 128,
            "query_samples": 12,
        },
        "suite_b": {
            "seq_lens": [64, 96],
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 2,
            "served_num_layers": 4,
            "served_batch_size": 4,
            "beam_size": 4,
            "top_k": 4,
            "group_size": 16,
            "num_sink_tokens": 4,
            "recent_window": 16,
            "warmup_runs": 1,
            "timed_runs": 2,
            "fidelity_prompts": 2,
            "long_model_train_steps": 4,
        },
        "suite_c": {
            "rq_hidden_dim": 32,
            "rq_embed_dim": 16,
            "rq_num_levels": 3,
            "rq_codebook_size": 8,
            "rq_warmup_epochs": 4,
            "sft_warmup_steps": 4,
            "d_model": 32,
            "n_heads": 2,
            "n_layers": 1,
            "num_rounds": 2,
            "tokenizer_steps_per_round": 2,
            "recommender_steps_per_round": 4,
            "batch_size": 16,
            "tokenizer_lr": 0.0005,
            "recommender_lr": 0.002,
            "sia_weight": 0.2,
            "psa_weight": 0.25,
            "balance_weight": 0.15,
            "top_k": 4,
            "beam_size": 6,
        },
        "outputs": {
            "json_path": "out/rec_scale.json",
            "chart_path": "out/rec_scale.png",
        },
    }
    cfg_path = tmp_path / "mini_rec_scale.yaml"
    cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    code = cli_main(
        [
            "bench-rec-scale",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--root-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Suite A" in captured.out
    assert "Suite B1" in captured.out
    assert "Suite B2" in captured.out
    assert "Suite C" in captured.out

    json_out = tmp_path / "out" / "rec_scale.json"
    chart_out = tmp_path / "out" / "rec_scale.png"
    assert json_out.exists()
    assert chart_out.exists() and chart_out.stat().st_size > 10_000

    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed["suite_a"]["records"]) == 2
    assert len(parsed["suite_b"]["latency_records"]) == 2 * 4
    assert len(parsed["suite_b"]["fidelity_records"]) == 5
    assert len(parsed["suite_c"]["records"]) == 4


def test_cli_bench_sparse_smoke_cpu_with_plot(tmp_path: Path, capsys: object) -> None:
    mini_cfg = {
        "suite_name": "sparse_smoke_cpu",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "profiling": {"warmup_runs": 1, "timed_runs": 2},
        "model": {
            "batch_size": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 16,
            "num_layers": 2,
        },
        "nsa": {
            "compress_block_size": 8,
            "compress_stride": 4,
            "select_block_size": 16,
            "num_selected_blocks": 4,
            "num_initial_blocks": 1,
            "num_local_blocks": 1,
            "window_size": 32,
            "compress_mode": "mlp_residual",
            "query_chunk_size": 32,
            "gate_calib_steps": 5,
            "gate_calib_lr": 0.05,
        },
        "suite_a": {
            "seq_lens": [128, 192],
            "methods": ["dense_sdpa", "sliding_window", "block_topk", "nsa_3branch"],
        },
        "suite_b": {
            "seq_len": 192,
            "depths": [0.25, 0.55],
            "trials_per_depth": 1,
            "needle_len": 4,
            "num_sink_tokens": 4,
            "recent_window": 16,
            "num_outlier_channels": 2,
        },
        "suite_c": {
            "seq_len": 192,
            "group_size": 16,
            "num_sink_tokens": 4,
            "recent_window": 16,
            "methods": [
                "dense_fp16",
                "nsa_fp16",
                "nsa_naive_int4",
                "nsa_sink_kivi_int4",
                "nsa_naive_int2",
                "nsa_sink_kivi_int2",
            ],
        },
        "outputs": {
            "json_path": "out/sparse_results.json",
            "chart_path": "out/sparse_frontier.png",
        },
    }
    cfg_path = tmp_path / "mini_sparse.yaml"
    cfg_path.write_text(yaml.safe_dump(mini_cfg), encoding="utf-8")

    code = cli_main(
        [
            "bench-sparse",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--root-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Suite A" in captured.out
    assert "Suite B" in captured.out
    assert "Suite C" in captured.out

    json_out = tmp_path / "out" / "sparse_results.json"
    chart_out = tmp_path / "out" / "sparse_frontier.png"
    assert json_out.exists()
    assert chart_out.exists() and chart_out.stat().st_size > 10_000

    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed["suite_a"]["records"]) == 2 * 4
    assert len(parsed["suite_b"]["records"]) == 2 * 4
    assert len(parsed["suite_c"]["records"]) == 6
