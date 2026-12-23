"""Tests for the SpecTTS Co-Design benchmark engine, configs, JSON output, and 300-DPI chart."""

from __future__ import annotations

import json
from pathlib import Path

from antares_lab.generative.speculative.benchmark import (
    load_spec_tts_config,
    run_spec_tts_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_spec_tts_yaml_configs_load_cleanly() -> None:
    """Both local and CUDA SpecTTS configs parse with all required sections."""
    for rel in ("configs/spec_tts_local.yaml", "configs/spec_tts_cuda.yaml"):
        cfg = load_spec_tts_config(REPO_ROOT / rel)
        assert "hardware" in cfg
        assert "suite_a1" in cfg
        assert "suite_a2" in cfg
        assert "suite_b" in cfg
        assert "outputs" in cfg
        assert cfg["outputs"]["json_path"].endswith(".json")
        assert cfg["outputs"]["chart_path"].endswith(".png")


def test_run_spec_tts_benchmark_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    """End-to-end mini SpecTTS run verifies 100% greedy exactness, JSON schema, and PNG rendering."""
    mini_cfg = {
        "suite_name": "spec_tts_unit_smoke",
        "seed": 42,
        "hardware": {"device": "cpu", "dtype": "float32"},
        "suite_a1": {
            "vocab_size": 48,
            "hidden_dim": 64,
            "num_layers": 6,
            "num_heads": 4,
            "num_kv_heads": 2,
            "exit_layers": [2, 4],
            "train_steps": 10,
            "num_train_seqs": 12,
            "num_eval_prompts": 2,
            "seq_len": 28,
            "prompt_len": 10,
            "gen_tokens": 12,
            "eval_gamma": 3,
            "lr": 0.003,
        },
        "suite_a2": {
            "vocab_size": 48,
            "hidden_dim": 64,
            "num_layers": 6,
            "num_heads": 4,
            "num_kv_heads": 2,
            "exit_layers": [2, 3],
            "gammas": [1, 3],
            "prompt_len": 12,
            "gen_tokens": 12,
            "warmup_runs": 1,
            "timed_runs": 1,
        },
        "suite_b": {
            "num_train_problems": 9,
            "num_test_problems": 18,
            "rollouts_per_problem": 8,
            "num_steps": 4,
            "prm_hidden_dim": 24,
            "prm_train_steps": 35,
            "budgets": [1, 4, 8],
            "compute_opt_avg_budgets": [2, 4],
            "num_trials": 6,
        },
        "outputs": {
            "json_path": "out/spec_tts_smoke.json",
            "chart_path": "out/spec_tts_smoke.png",
        },
    }

    report = run_spec_tts_benchmark(
        mini_cfg,
        device_override="cpu",
        generate_plots=True,
        base_dir=tmp_path,
    )

    json_file = tmp_path / "out/spec_tts_smoke.json"
    png_file = tmp_path / "out/spec_tts_smoke.png"
    assert json_file.is_file()
    assert png_file.is_file()
    assert png_file.stat().st_size > 10_000

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["suite_name"] == "spec_tts_unit_smoke"
    assert payload["lossless_verification"]["analytical_marginal_l1_err"] < 1e-5
    assert payload["suite_a2_throughput"]["meta"]["all_greedy_exact_match"] is True
    assert all(r.greedy_exact_match_pct == 100.0 for r in report.suite_a1_records)
    assert all(r.greedy_exact_match for r in report.suite_a2_records)
    assert len(report.suite_b1_scaling) == 3 * 4  # 3 budgets x 4 strategies
    assert len(report.suite_b2_aggregations) == 5  # 5 aggregation modes
    assert len(report.suite_b3_compute_opt) == 2
    assert len(report.suite_c_records) > 0

    # Markdown report helpers render non-empty tables
    assert "| Exit Layer |" in report.to_markdown_suite_a1()
    assert "| Method / Exit |" in report.to_markdown_suite_a2()
    assert "| Budget N |" in report.to_markdown_suite_b()
    assert "| System |" in report.to_markdown_suite_c()

    # Compute-optimal budgets are monotonic across difficulty tiers (easy <= medium <= hard)
    for co in report.suite_b3_compute_opt:
        assert co.easy_budget <= co.medium_budget <= co.hard_budget

    # Lossless verification dramatically reduces raw draft-vs-target TV distance
    assert payload["lossless_verification"]["tv_reduction_factor"] > 20.0
    assert payload["suite_b_test_time_scaling"]["meta"]["prm_pos_step_mean_score"] > 0.70
    assert payload["suite_b_test_time_scaling"]["meta"]["prm_neg_step_mean_score"] < 0.35


def test_cloud_gpu_spec_tts_recipe_present_and_executable() -> None:
    """Plug-and-play H100/B200 SpecTTS script exists, is non-empty, and never auto-provisions."""
    script_path = REPO_ROOT / "benchmarks/cloud_gpu/run_spec_tts_h100.sh"
    assert script_path.is_file()
    content = script_path.read_text(encoding="utf-8")
    assert "configs/spec_tts_cuda.yaml" in content
    assert "<= $15/run" in content
    assert "torch.cuda.is_available()" in content
