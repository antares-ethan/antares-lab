"""Tests for Sprint 5 Day 2 HW/SW co-design kernel benchmark & 300-DPI chart suite."""

from __future__ import annotations

import json
from pathlib import Path

from antares_lab.kernels.benchmark import (
    load_kernel_codesign_config,
    run_kernel_codesign_benchmark,
)


def test_kernel_codesign_configs_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("kernel_codesign_local.yaml", "kernel_codesign_cuda.yaml"):
        cfg = load_kernel_codesign_config(root / "configs" / name)
        assert cfg["suite_name"]
        assert "hardware" in cfg
        assert "suite_a" in cfg
        assert "suite_c" in cfg
        assert "outputs" in cfg


def test_kernel_codesign_benchmark_smoke_and_invariants(tmp_path: Path) -> None:
    cfg = {
        "suite_name": "kernel_codesign_smoke",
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
            "arbor_budget": 8,
        },
        "outputs": {
            "json_path": "out/kernel_smoke.json",
            "chart_path": "out/kernel_smoke.png",
        },
    }

    report = run_kernel_codesign_benchmark(
        cfg,
        device_override="cpu",
        generate_plots=True,
        base_dir=tmp_path,
    )

    # 1. Artifacts created & JSON parseable and hardware-neutral
    json_path = tmp_path / "out" / "kernel_smoke.json"
    png_path = tmp_path / "out" / "kernel_smoke.png"
    assert json_path.exists()
    assert png_path.exists()
    assert png_path.stat().st_size > 15_000
    raw_json = json_path.read_text(encoding="utf-8")
    payload = json.loads(raw_json)
    assert payload["suite_name"] == "kernel_codesign_smoke"
    assert payload["hardware"]["device_type"] == "cpu"
    assert payload["hardware"]["device_name"].startswith("CPU (")

    # 2. Suite A: Zero-materialization fused decode reduces scratchpad and keeps exact parity
    assert report.suite_a_meta["max_scratch_memory_reduction"] >= 4.0
    assert report.suite_a_meta["worst_fused_max_abs_err"] < 1e-4
    assert report.suite_a_meta["min_fused_cosine_sim"] > 0.99999
    assert report.suite_a_meta["min_argmax_match_rate"] == 1.0
    # DivMerge co-design record must be present and numerically exact
    dm_records = [r for r in report.suite_a_decode if r.with_divmerge_weights]
    assert len(dm_records) == 2
    assert all(r.max_abs_err < 1e-4 and r.argmax_match_rate == 1.0 for r in dm_records)

    # 3. Suite B: 100% equivalence pass + 4/4 adversarial faults rejected
    assert report.suite_b_meta["all_regimes_passed"] is True
    assert (
        report.suite_b_meta["total_equivalence_passed"]
        == (report.suite_b_meta["total_equivalence_cases"])
    )
    assert report.suite_b_meta["adversarial_faults_injected"] == 4
    assert report.suite_b_meta["adversarial_faults_rejected"] == 4

    # 4. Suite C: Arbor improves over root and produces 0-unmasked Triton kernels
    assert len(report.suite_c_arbor) == 4
    for run in report.suite_c_arbor:
        assert run.arbor_best_speedup >= run.root_speedup
        assert run.arbor_best_hbm_reduction > 4.0
        assert run.triton_unmasked_loads == 0
        assert run.triton_masked_loads >= 7

    # 5. Markdown formatters render cleanly
    assert "Unfused Materialize" in report.to_markdown_suite_a()
    assert "PASS" in report.to_markdown_suite_b()
    assert "h100_sxm" in report.to_markdown_suite_c()
