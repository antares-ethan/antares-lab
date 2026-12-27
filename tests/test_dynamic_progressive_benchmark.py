"""Tests for Sprint 4 Day 2 dynamic multi-slice & cross-layer progressive VLM benchmark suite."""

from __future__ import annotations

import json
from pathlib import Path

from antares_lab.generative.vision_token_pruning.dynamic_progressive_benchmark import (
    load_dynamic_progressive_config,
    run_dynamic_progressive_benchmark,
)


def test_dynamic_progressive_configs_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("dynamic_progressive_local.yaml", "dynamic_progressive_cuda.yaml"):
        cfg = load_dynamic_progressive_config(root / "configs" / name)
        assert cfg["suite_name"]
        assert "workload" in cfg
        assert "suite_a" in cfg
        assert "suite_b" in cfg
        assert "suite_c" in cfg
        assert "outputs" in cfg


def test_dynamic_progressive_benchmark_smoke_and_invariants(tmp_path: Path) -> None:
    cfg = {
        "suite_name": "dynamic_progressive_smoke",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "tiling_probe": {
            "image_sizes_px": [[560, 560], [1120, 1680]],
            "tile_max_tokens": 256,
        },
        "workload": {
            "dense_grid": [8, 8],
            "sparse_grid": [8, 8],
            "compact_grid": [6, 6],
            "num_probe_queries": 12,
        },
        "suite_a": {
            "keep_ratios": [0.25, 0.35, 0.50],
            "reference_keep_ratio": 0.35,
        },
        "suite_b": {
            "num_layers": 4,
            "hidden_dim": 64,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "num_prefix_tokens": 8,
            "num_suffix_tokens": 8,
            "final_keep_ratios": [0.25, 0.35],
            "horizon_ratio": 0.75,
            "warmup_runs": 1,
            "timed_runs": 1,
        },
        "suite_c": {
            "keep_ratios": [0.35, 0.25],
            "group_size": 16,
            "num_sink_tokens": 4,
            "recent_window": 16,
        },
        "outputs": {
            "json_path": "out/smoke.json",
            "chart_path": "out/smoke.png",
        },
    }

    report = run_dynamic_progressive_benchmark(
        cfg,
        device_override="cpu",
        generate_plots=True,
        base_dir=tmp_path,
    )

    # 1. Artifacts emitted and JSON parseable
    json_path = tmp_path / "out" / "smoke.json"
    png_path = tmp_path / "out" / "smoke.png"
    assert json_path.exists()
    assert png_path.exists()
    assert png_path.stat().st_size > 10_000
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["suite_name"] == "dynamic_progressive_smoke"

    # 2. Suite A: Dynamic + DivMerge beats Uniform + DivMerge on foreground recall & L2 error
    dyn_25 = next(
        r
        for r in report.suite_a_sweep
        if r.method == "dynamic_divmerge" and abs(r.keep_ratio - 0.25) < 1e-6
    )
    uni_25 = next(
        r
        for r in report.suite_a_sweep
        if r.method == "uniform_divmerge" and abs(r.keep_ratio - 0.25) < 1e-6
    )
    assert dyn_25.foreground_recall > uni_25.foreground_recall + 0.15
    assert dyn_25.query_attn_rel_l2_err < uni_25.query_attn_rel_l2_err

    dyn_35 = next(
        r
        for r in report.suite_a_sweep
        if r.method == "dynamic_divmerge" and abs(r.keep_ratio - 0.35) < 1e-6
    )
    uni_35 = next(
        r
        for r in report.suite_a_sweep
        if r.method == "uniform_divmerge" and abs(r.keep_ratio - 0.35) < 1e-6
    )
    assert dyn_35.foreground_recall > uni_35.foreground_recall + 0.08
    assert dyn_35.query_attn_rel_l2_err < uni_35.query_attn_rel_l2_err * 0.20

    # 3. Suite B: Hybrid Dynamic + Pyramid absorbs residual mass beyond kept ratio and cuts KV
    hyb_25 = next(
        r
        for r in report.suite_b_progressive
        if r.schedule_key == "hybrid_dynamic_pyramid" and abs(r.final_keep_ratio - 0.25) < 1e-6
    )
    assert 0.25 < hyb_25.retained_token_mass_ratio <= 1.0 + 1e-5
    assert hyb_25.kv_reduction_pct > 35.0
    assert hyb_25.flops_speedup > 1.5
    assert hyb_25.text_suffix_cosine_sim > 0.99

    # 4. Suite C: Joint Progressive + Sink-KIVI achieves multiplicative KV compression
    assert report.suite_c_meta["best_4bit_compression"] > 3.5
    assert (
        report.suite_c_meta["best_2bit_compression"] > report.suite_c_meta["best_4bit_compression"]
    )
    assert report.suite_c_meta["best_4bit_attn_cos"] > 0.90

    # 5. Markdown formatters produce non-empty tables
    assert "| Method |" in report.to_markdown_suite_a()
    assert "| Schedule |" in report.to_markdown_suite_b()
    assert "| Co-Design Point |" in report.to_markdown_suite_c()
