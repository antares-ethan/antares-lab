"""Reproducible Rec-Agent Scale Co-Design benchmark CLI (CSR Trie x Sink-KIVI x ETEGRec).

Usage:
    python benchmarks/bench_rec_agent_scale.py --config configs/rec_agent_scale_local.yaml
"""

from __future__ import annotations

import argparse

from antares_lab.rec_agent.scale_benchmark import (
    load_scale_benchmark_config,
    run_rec_agent_scale_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Antares Lab Generative Rec-Agent Scale Co-Design Benchmark: "
            "1M Compressed CSR/Bitset Trie x Long-History Sink-KIVI KV Quantization x "
            "ETEGRec Joint Alignment Ablation."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rec_agent_scale_local.yaml",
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
    config = load_scale_benchmark_config(args.config)
    report = run_rec_agent_scale_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
    )
    hw = report.hardware
    t = report.timings_sec
    print(
        f"\nAntares Lab Rec-Agent Scale Co-Design Benchmark Complete · {hw['device_name']} · "
        f"PyTorch {hw['torch_version']} (KV={hw['kv_dtype']}) · Total={t['total_sec']:.2f}s"
    )

    print("\n### Suite A · Million-Scale Compressed CSR/Bitset Prefix-Trie Scaling\n")
    print(report.to_markdown_suite_a())

    sb = report.suite_b_meta
    print(
        f"\n### Suite B1 · Long-History rec_agent x Sink-KIVI Serving Latency "
        f"(Beam={sb['beam_size']}, Top-{sb['top_k']}, "
        f"Served={sb['served_num_layers']}L x B={sb['served_batch_size']})\n"
    )
    print(report.to_markdown_suite_b_latency())

    print(
        f"\n### Suite B2 · KV Quantization Fidelity Co-Design Frontier @ S={sb['max_seq_len']} "
        f"(G={sb['group_size']}, Sink={sb['num_sink_tokens']}, Recent={sb['recent_window']})\n"
    )
    print(report.to_markdown_suite_b_fidelity())

    sc = report.suite_c_meta
    print(
        f"\n### Suite C · ETEGRec Joint End-to-End Alignment vs. Decoupled SFT "
        f"(Matched {sc['matched_recommender_steps']} Rec Steps, {sc['num_test_sessions']} Test Sessions)\n"
    )
    print(report.to_markdown_suite_c())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
