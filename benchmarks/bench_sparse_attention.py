"""Reproducible Native Sparse Attention (NSA) scaling, NIAH & Sink-KIVI co-design benchmark CLI.

Usage:
    python benchmarks/bench_sparse_attention.py --config configs/sparse_attn_local.yaml
"""

from __future__ import annotations

import argparse

from antares_lab.generative.sparse_attention.benchmark import (
    load_sparse_attn_config,
    run_sparse_attention_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Antares Lab Native Sparse Attention (NSA) Decode Scaling, "
            "Needle-in-a-Haystack Retrieval & Joint NSA x Sink-KIVI Co-Design benchmark."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sparse_attn_local.yaml",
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
    config = load_sparse_attn_config(args.config)
    report = run_sparse_attention_benchmark(
        config,
        device_override=args.device,
        generate_plots=not args.no_plots,
    )
    hw = report.hardware
    print(
        f"\nAntares Lab Sparse Attention Benchmark Complete · {hw['device_name']} · "
        f"PyTorch {hw['torch_version']} ({hw['dtype']})"
    )

    sa = report.suite_a_meta
    print(
        f"\n### Suite A · Long-Context Decode Scaling & Active KV Efficiency "
        f"(B={sa['batch_size']}, H_q={sa['num_heads']}, H_kv={sa['num_kv_heads']}, "
        f"D_head={sa['head_dim']})\n"
    )
    print(report.to_markdown_suite_a())

    sb = report.suite_b_meta
    print(
        f"\n### Suite B · Needle-in-a-Haystack Depth & Boundary-Straddling Profile "
        f"(S={sb['seq_len']}, Needle={sb['needle_len']} tok, "
        f"Trials/Depth={sb['trials_per_depth']})\n"
    )
    print(report.to_markdown_suite_b())

    sc = report.suite_c_meta
    print(
        f"\n### Suite C · Joint NSA 3-Branch x Sink-KIVI Co-Design Frontier "
        f"(S={sc['seq_len']}, L={sc['num_layers']}, G={sc['group_size']})\n"
    )
    print(report.to_markdown_suite_c())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
