"""Reproducible AI-Driven HW/SW Co-Design & Fused Sink-KIVI Kernel Benchmark CLI.

Usage:
    python benchmarks/bench_kernel_codesign.py --config configs/kernel_codesign_local.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from antares_lab.kernels.benchmark import (
    load_kernel_codesign_config,
    run_kernel_codesign_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Antares Lab AI-Driven HW/SW Co-Design Benchmark: zero-materialization "
            "Sink-KIVI decode, differential equivalence & reward-hacking audit, Arbor UCB1 "
            "schedule search, H100/B200 analytical roofline, and live Triton CUDA probe."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/kernel_codesign_local.yaml",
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
        help="Skip regenerating 300-DPI PNG charts.",
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=None,
        help="Optional output base directory (default: current working directory).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_kernel_codesign_config(args.config)
    report = run_kernel_codesign_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
        base_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    t = report.timings_sec
    print(
        f"\nAntares Lab HW/SW Co-Design Kernel Benchmark Complete · "
        f"{hw['device_name']} · PyTorch {hw['torch_version']} ({hw['dtype']}) · "
        f"Total={t['total_sec']:.2f}s"
    )

    sa = report.suite_a_meta
    print(
        f"\n### Suite A · Zero-Materialization Sink-KIVI Decode "
        f"(Peak Scratch Cut={sa['max_scratch_memory_reduction']:.1f}x, "
        f"Worst Max Abs={sa['worst_fused_max_abs_err']:.2e}, "
        f"Min Cos={sa['min_fused_cosine_sim']:.6f})\n"
    )
    print(report.to_markdown_suite_a())

    sb = report.suite_b_meta
    print(
        f"\n### Suite B · Differential Equivalence & Adversarial Gate "
        f"({sb['total_equivalence_passed']}/{sb['total_equivalence_cases']} PASS, "
        f"Faults Rejected={sb['adversarial_faults_rejected']}/{sb['adversarial_faults_injected']})\n"
    )
    print(report.to_markdown_suite_b())

    sc = report.suite_c_meta
    print(
        f"\n### Suite C · Verifier-Gated Arbor UCB1 Search & Roofline "
        f"(H100 4-bit={sc['h100_4bit_best_speedup']:.2f}x / {sc['h100_4bit_hbm_reduction']:.2f}x HBM, "
        f"B200 2-bit={sc['b200_2bit_best_speedup']:.2f}x / {sc['b200_2bit_hbm_reduction']:.2f}x HBM)\n"
    )
    print(report.to_markdown_suite_c())

    sd = report.suite_d_live_triton
    print(f"\n### Suite D · Live CUDA + Triton Probe: {sd.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
