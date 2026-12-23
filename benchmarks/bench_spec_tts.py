"""Reproducible SpecTTS Co-Design benchmark CLI (Layer-Skip Self-Spec x PRM TTS).

Usage:
    python benchmarks/bench_spec_tts.py --config configs/spec_tts_local.yaml
"""

from __future__ import annotations

import argparse

from antares_lab.generative.speculative.benchmark import (
    load_spec_tts_config,
    run_spec_tts_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Antares Lab SpecTTS Co-Design Benchmark: "
            "Layer-Skip Self-Speculative Decoding (Skip Ratio x Draft K) x "
            "Neural PRM Test-Time Compute Scaling & Compute-Optimal Allocation."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/spec_tts_local.yaml",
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
    config = load_spec_tts_config(args.config)
    report = run_spec_tts_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
    )
    hw = report.hardware
    t = report.timings_sec
    lv = report.lossless_verification
    print(
        f"\nAntares Lab SpecTTS Co-Design Benchmark Complete · {hw['device_name']} · "
        f"PyTorch {hw['torch_version']} ({hw['dtype']}) · Total={t['total_sec']:.2f}s"
    )
    print(
        f"Lossless Rejection Sampling Check: Analytical L1={lv['analytical_marginal_l1_err']:.2e} · "
        f"MC TV={lv['empirical_tv_err']:.4f} (vs Raw TV={lv['raw_draft_target_tv']:.4f}, "
        f"{lv['tv_reduction_factor']:.1f}x reduction)"
    )

    print("\n### Suite A1 · Multi-Exit Self-Distillation Alignment (Held-Out Traces)\n")
    print(report.to_markdown_suite_a1())

    a2 = report.suite_a2_meta
    print(
        f"\n### Suite A2 · Wall-Clock Throughput Sweep ({a2['num_layers']}L D={a2['hidden_dim']}, "
        f"{a2['params_millions']}M params, {a2['gen_tokens']} tokens)\n"
    )
    print(report.to_markdown_suite_a2())

    sb = report.suite_b_meta
    print(
        f"\n### Suite B · Neural PRM Test-Time Compute Scaling "
        f"({sb['num_test_problems']} Problems x {sb['rollouts_per_problem']} Rollouts)\n"
    )
    print(report.to_markdown_suite_b())

    sc = report.suite_c_meta
    print(
        f"\n### Suite C · SpecTTS End-to-End Frontier "
        f"(Equal-Latency Gain=+{sc['equal_latency_acc_gain_pp']:.1f} pp, "
        f"Max-N Speedup={sc['end_to_end_speedup_at_max_n']:.2f}x)\n"
    )
    print(report.to_markdown_suite_c())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
