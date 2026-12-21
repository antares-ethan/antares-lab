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


def test_top_level_v04_exports_and_version() -> None:
    assert antares_lab.__version__ == "0.4.0"
    required = {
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
