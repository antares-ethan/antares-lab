"""CLI runner for the GLM-5.4 Loop Transformer 48h empirical benchmark suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from antares_lab.generative.speculative.loop_benchmark import (
    load_loop_benchmark_config,
    run_loop_transformer_benchmark,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Antares Lab GLM-5.4 Loop Transformer empirical analysis benchmark."
    )
    parser.add_argument(
        "--config",
        default="configs/glm54_loop_local.yaml",
        help="Path to YAML benchmark configuration.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override device from config (auto/cuda/mps/cpu).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip 300-DPI chart rendering.",
    )
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Base directory for output JSON/PNG paths (default: CWD).",
    )
    args = parser.parse_args(argv)

    cfg = load_loop_benchmark_config(args.config)
    report = run_loop_transformer_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        base_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | "
        f"PyTorch {hw['torch_version']} ({hw['dtype']})"
    )
    print("\n### Suite B · Cross-Loop Hybrid KV Sharing Frontier\n")
    print(report.to_markdown_suite_b())
    print("\n### Suite C1 · Self-Distillation Alignment (1-Loop Full vs Post-Loop-1 Exit)\n")
    print(report.to_markdown_suite_c1())
    print("\n### Suite C2 · Real Wall-Clock Loop-Depth Self-Speculation\n")
    print(report.to_markdown_suite_c2())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
