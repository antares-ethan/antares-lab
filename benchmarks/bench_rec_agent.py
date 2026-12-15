"""Reproducible End-to-End Generative Recommendation Agent benchmark script.

Usage:
    python benchmarks/bench_rec_agent.py --config configs/rec_agent_local.yaml
"""

from __future__ import annotations

import argparse

from antares_lab.rec_agent.benchmark import (
    load_yaml_config,
    run_rec_agent_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Antares Lab Generative Recommendation Agent 5-system ablation benchmark."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rec_agent_local.yaml",
        help="Path to YAML benchmark configuration file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override (auto, cuda, mps, cpu).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG ablation charts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_yaml_config(args.config)
    report = run_rec_agent_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
    )
    hw = report.hardware
    rq = report.rq_vae_diagnostics
    timings = report.timings_sec
    print(
        f"\nAntares Lab Rec-Agent Benchmark Complete · {hw['device_name']} · "
        f"PyTorch {hw['torch_version']} · Total={timings['total_sec']:.2f}s"
    )
    print(
        f"RQ-VAE Diagnostics · Util={rq['mean_codebook_utilization'] * 100:.1f}% · "
        f"RawCollision={rq['raw_collision_rate'] * 100:.1f}% · "
        f"ReconMSE={rq['recon_mse']:.5f} · UniqueSIDs={rq['unique_sids']}/{rq['num_items']}"
    )
    print("\n### 5-System End-to-End Ablation Results\n")
    print(report.to_markdown_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
