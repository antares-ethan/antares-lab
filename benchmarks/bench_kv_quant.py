"""Reproducible Sink-Aware KV-Cache Quantization & DivMerge Co-Design benchmark CLI.

Usage:
    python benchmarks/bench_kv_quant.py --config configs/kv_quant_local.yaml
"""

from __future__ import annotations

import argparse

from antares_lab.generative.kv_quant.benchmark import (
    load_kv_quant_config,
    run_kv_quant_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Antares Lab KV-Cache Quantization Ablation & "
            "Joint DivMerge x Sink-KIVI Co-Design benchmark."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/kv_quant_local.yaml",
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
    config = load_kv_quant_config(args.config)
    report = run_kv_quant_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
    )
    hw = report.hardware
    print(
        f"\nAntares Lab KV-Quant Benchmark Complete · {hw['device_name']} · "
        f"PyTorch {hw['torch_version']} ({hw['dtype']})"
    )
    sa = report.suite_a_meta
    print(
        f"\n### Suite A · Long-Context KV Quantization Ablation "
        f"(S={sa['seq_len']}, L={sa['num_layers']}, G={sa['group_size']}, "
        f"Sink Mass={sa['baseline_sink_mass_pct']:.1f}%)\n"
    )
    print(report.to_markdown_suite_a())

    sb = report.suite_b_meta
    print(
        f"\n### Suite B · Joint DivMerge x Sink-KIVI Co-Design Frontier "
        f"(N={sb['visual_seq_len']}, L={sb['num_layers']}, G={sb['group_size']})\n"
    )
    print(report.to_markdown_suite_b())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
