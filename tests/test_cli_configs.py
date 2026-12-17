"""Tests for YAML configs, CLI entrypoint, and end-to-end mini benchmark smoke run."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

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

    for rec_rel in ("configs/rec_agent_local.yaml", "configs/rec_agent_cuda.yaml"):
        rec_cfg = load_yaml_config(REPO_ROOT / rec_rel)
        assert "suite_name" in rec_cfg
        assert "rq_vae" in rec_cfg and "grpo" in rec_cfg and "sft" in rec_cfg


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
