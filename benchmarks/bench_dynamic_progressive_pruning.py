"""Reproducible Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Pruning CLI.

Usage:
    python benchmarks/bench_dynamic_progressive_pruning.py --config configs/dynamic_progressive_local.yaml
"""

from __future__ import annotations

import argparse

from antares_lab.generative.vision_token_pruning.dynamic_progressive_benchmark import (
    load_dynamic_progressive_config,
    run_dynamic_progressive_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Antares Lab Dynamic Multi-Slice Token Budgeting & Cross-Layer Progressive "
            "VLM Pruning Benchmark (Dynamic vs. Uniform, Progressive TTFT/KV/Recall, and "
            "Joint Sink-KIVI KV Quantization Co-Design)."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dynamic_progressive_local.yaml",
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_dynamic_progressive_config(args.config)
    report = run_dynamic_progressive_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
    )
    hw = report.hardware
    t = report.timings_sec
    print(
        f"\nAntares Lab Dynamic Multi-Slice & Progressive VLM Pruning Benchmark Complete · "
        f"{hw['device_name']} · PyTorch {hw['torch_version']} ({hw['dtype']}) · "
        f"Total={t['total_sec']:.2f}s"
    )
    tp = report.tiling_plan_summary
    print(
        f"Native Tiling Plan Check: {tp['input_images']} mixed images -> "
        f"{tp['planned_slices']} slices ({tp['thumbnail_slices']} thumbnail, "
        f"{tp['total_planned_tokens']} planned tokens)"
    )

    sa = report.suite_a_meta
    print(
        f"\n### Suite A · Multi-Image Dynamic vs. Uniform Budget Allocation "
        f"({sa['total_original_tokens']} Tokens, +{sa['fg_recall_gain_pp_at_ref']:.1f} pp FG Recall "
        f"& {sa['rel_l2_reduction_factor_at_ref']:.1f}x Lower L2 Err at {sa['reference_keep_ratio'] * 100:.0f}%)\n"
    )
    print(report.to_markdown_suite_a())

    sb = report.suite_b_meta
    print(
        f"\n### Suite B · Cross-Layer Progressive Prefill "
        f"({sb['num_layers']}L D={sb['hidden_dim']}, {sb['params_millions']:.1f}M params, "
        f"Dense S={sb['dense_seq_len']})\n"
    )
    print(report.to_markdown_suite_b())

    sc = report.suite_c_meta
    print(
        f"\n### Suite C · Joint Progressive Pruning x Sink-KIVI KV Co-Design "
        f"(Best 4-bit={sc['best_4bit_compression']:.1f}x / Cos={sc['best_4bit_attn_cos']:.4f}, "
        f"Best 2-bit={sc['best_2bit_compression']:.1f}x / Cos={sc['best_2bit_attn_cos']:.4f})\n"
    )
    print(report.to_markdown_suite_c())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
