"""Reproducible Vision Token Pruning benchmark CLI script.

Usage:
    python benchmarks/bench_vision_pruning.py --config configs/apple_silicon_mps.yaml
"""

from __future__ import annotations

import argparse

from antares_lab.generative.vision_token_pruning.benchmark import (
    load_yaml_config,
    run_vision_pruning_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Antares Lab Vision Token Pruning benchmark and generate figures."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/apple_silicon_mps.yaml",
        help="Path to YAML benchmark config file.",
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
        help="Skip regenerating PNG charts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_yaml_config(args.config)
    report = run_vision_pruning_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
    )
    hw = report.hardware
    print(
        f"\nAntares Lab Benchmark Complete · {hw['device_name']} · "
        f"PyTorch {hw['torch_version']} ({hw['dtype']})"
    )
    for grid in report.config["grid_sizes"]:
        seq_len = int(grid) * int(grid)
        print(f"\n### Sequence Length N={seq_len} ({grid}x{grid})\n")
        print(report.to_markdown_table(seq_len=seq_len))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
