"""Tests for antares_lab.core: device resolution, seeding, profiling, and reporting."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from antares_lab.core import (
    BenchmarkRecord,
    BenchmarkReport,
    collect_device_info,
    profile_callable,
    resolve_device,
    seed_everything,
)


def test_resolve_device_auto_and_cpu() -> None:
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cuda", "mps", "cpu"}
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_device_invalid_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu:0")


def test_collect_device_info_fields() -> None:
    info = collect_device_info(torch.device("cpu"))
    payload = info.to_dict()
    assert payload["device"] == "cpu"
    assert payload["torch_version"] == torch.__version__
    assert isinstance(payload["python_version"], str)
    assert isinstance(payload["mps_available"], bool)
    assert isinstance(payload["cuda_available"], bool)


def test_seed_everything_reproducibility() -> None:
    seed_everything(1234)
    py_a = [random.random() for _ in range(4)]
    np_a = np.random.randn(4)  # noqa: NPY002
    th_a = torch.randn(4)

    seed_everything(1234)
    py_b = [random.random() for _ in range(4)]
    np_b = np.random.randn(4)  # noqa: NPY002
    th_b = torch.randn(4)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.equal(th_a, th_b)

    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-1)


def test_profile_callable_statistics_invariants() -> None:
    x = torch.randn((32, 32))
    stats = profile_callable(lambda: x @ x, torch.device("cpu"), warmup=2, repeats=8)
    assert stats.warmup_runs == 2
    assert stats.timed_runs == 8
    assert stats.min_ms > 0.0
    assert stats.min_ms <= stats.median_ms <= stats.max_ms
    assert stats.p95_ms >= stats.median_ms
    assert stats.to_dict()["device"] == "cpu"

    with pytest.raises(ValueError, match="warmup"):
        profile_callable(lambda: None, torch.device("cpu"), warmup=-1, repeats=1)
    with pytest.raises(ValueError, match="repeats"):
        profile_callable(lambda: None, torch.device("cpu"), warmup=0, repeats=0)


def test_benchmark_report_json_and_markdown(tmp_path: Path) -> None:
    rec = BenchmarkRecord(
        strategy="div_merge",
        seq_len=576,
        hidden_dim=768,
        keep_ratio=0.5,
        kept_tokens=288,
        token_reduction_pct=50.0,
        kv_cache_mb=4.5,
        kv_cache_reduction_pct=50.0,
        prune_median_ms=1.2,
        prefill_median_ms=10.5,
        e2e_median_ms=11.7,
        e2e_p95_ms=12.1,
        prefill_speedup=1.8,
        e2e_speedup=1.6,
        pooled_cosine_sim=0.999,
        query_attn_cosine_sim=0.998,
        query_attn_rel_l2_err=0.05,
        foreground_recall=0.98,
        peak_memory_mb=128.0,
    )
    report = BenchmarkReport(
        suite_name="unit_test_suite",
        hardware={"device": "cpu"},
        config={"seed": 42},
        records=[rec],
    )
    out_json = report.save_json(tmp_path / "results.json")
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["suite_name"] == "unit_test_suite"
    assert len(loaded["records"]) == 1
    assert loaded["records"][0]["strategy"] == "div_merge"

    md = report.to_markdown_table(seq_len=576)
    assert "`div_merge`" in md
    assert "50%" in md
    assert "1.60×" in md
