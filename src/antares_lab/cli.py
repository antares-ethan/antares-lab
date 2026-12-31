"""Command-line entrypoint for Antares Lab (`antares-lab`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from antares_lab.core import collect_device_info, resolve_device


def _cmd_info(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    info = collect_device_info(device)
    print(json.dumps(info.to_dict(), indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    # Lazy import so `antares-lab info` stays lightweight without loading matplotlib
    from antares_lab.generative.vision_token_pruning.benchmark import (
        load_yaml_config,
        run_vision_pruning_benchmark,
    )

    cfg = load_yaml_config(args.config)
    report = run_vision_pruning_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        root_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | PyTorch {hw['torch_version']}"
    )
    for grid in report.config["grid_sizes"]:
        seq_len = int(grid) * int(grid)
        print(f"\n### N={seq_len}\n")
        print(report.to_markdown_table(seq_len=seq_len))
    return 0


def _cmd_bench_kv(args: argparse.Namespace) -> int:
    from antares_lab.generative.kv_quant.benchmark import (
        load_kv_quant_config,
        run_kv_quant_benchmark,
    )

    cfg = load_kv_quant_config(args.config)
    report = run_kv_quant_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        root_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | PyTorch {hw['torch_version']}"
    )
    print("\n### Suite A · Long-Context KV Quantization\n")
    print(report.to_markdown_suite_a())
    print("\n### Suite B · Joint DivMerge × Sink-KIVI Co-Design Frontier\n")
    print(report.to_markdown_suite_b())
    return 0


def _cmd_bench_sparse(args: argparse.Namespace) -> int:
    from antares_lab.generative.sparse_attention.benchmark import (
        load_sparse_attn_config,
        run_sparse_attention_benchmark,
    )

    cfg = load_sparse_attn_config(args.config)
    report = run_sparse_attention_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        root_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | PyTorch {hw['torch_version']}"
    )
    print("\n### Suite A · Long-Context Decode Scaling & Active KV Efficiency\n")
    print(report.to_markdown_suite_a())
    print("\n### Suite B · Needle-in-a-Haystack Depth & Boundary-Straddling Profile\n")
    print(report.to_markdown_suite_b())
    print("\n### Suite C · Joint NSA 3-Branch x Sink-KIVI Co-Design Frontier\n")
    print(report.to_markdown_suite_c())
    return 0


def _cmd_bench_rec(args: argparse.Namespace) -> int:
    from antares_lab.rec_agent.benchmark import (
        load_yaml_config,
        run_rec_agent_benchmark,
    )

    cfg = load_yaml_config(args.config)
    report = run_rec_agent_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        root_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | PyTorch {hw['torch_version']}"
    )
    print("\n### End-to-End Generative Rec Agent Ablation\n")
    print(report.to_markdown_table())
    return 0


def _cmd_bench_rec_scale(args: argparse.Namespace) -> int:
    from antares_lab.rec_agent.scale_benchmark import (
        load_scale_benchmark_config,
        run_rec_agent_scale_benchmark,
    )

    cfg = load_scale_benchmark_config(args.config)
    report = run_rec_agent_scale_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        base_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | "
        f"PyTorch {hw['torch_version']} (KV={hw['kv_dtype']})"
    )
    print("\n### Suite A · Million-Scale Compressed CSR/Bitset Prefix-Trie Scaling\n")
    print(report.to_markdown_suite_a())
    print("\n### Suite B1 · Long-History rec_agent x Sink-KIVI Serving Latency\n")
    print(report.to_markdown_suite_b_latency())
    print("\n### Suite B2 · KV Quantization Fidelity Co-Design Frontier\n")
    print(report.to_markdown_suite_b_fidelity())
    print("\n### Suite C · ETEGRec Joint End-to-End Alignment vs. Decoupled SFT\n")
    print(report.to_markdown_suite_c())
    return 0


def _cmd_bench_spec_tts(args: argparse.Namespace) -> int:
    from antares_lab.generative.speculative.benchmark import (
        load_spec_tts_config,
        run_spec_tts_benchmark,
    )

    cfg = load_spec_tts_config(args.config)
    report = run_spec_tts_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        base_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    lv = report.lossless_verification
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | "
        f"PyTorch {hw['torch_version']} ({hw['dtype']})"
    )
    print(
        f"Lossless Check: Analytical L1={lv['analytical_marginal_l1_err']:.2e} | "
        f"MC TV={lv['empirical_tv_err']:.4f} ({lv['tv_reduction_factor']:.1f}x reduction)"
    )
    print("\n### Suite A1 · Multi-Exit Self-Distillation Alignment\n")
    print(report.to_markdown_suite_a1())
    print("\n### Suite A2 · Layer-Skip Wall-Clock Throughput Sweep\n")
    print(report.to_markdown_suite_a2())
    print("\n### Suite B · Neural PRM Test-Time Compute Scaling\n")
    print(report.to_markdown_suite_b())
    print("\n### Suite C · Joint SpecTTS Co-Design Frontier\n")
    print(report.to_markdown_suite_c())
    return 0


def _cmd_bench_loop(args: argparse.Namespace) -> int:
    from antares_lab.generative.speculative.loop_benchmark import (
        load_loop_benchmark_config,
        run_loop_transformer_benchmark,
    )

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


def _cmd_bench_vlm_dynamic(args: argparse.Namespace) -> int:
    from antares_lab.generative.vision_token_pruning.dynamic_progressive_benchmark import (
        load_dynamic_progressive_config,
        run_dynamic_progressive_benchmark,
    )

    cfg = load_dynamic_progressive_config(args.config)
    report = run_dynamic_progressive_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        base_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    tp = report.tiling_plan_summary
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | "
        f"PyTorch {hw['torch_version']} ({hw['dtype']})"
    )
    print(
        f"Native Tiling Plan: {tp['input_images']} images -> {tp['planned_slices']} slices "
        f"({tp['thumbnail_slices']} thumbnails, {tp['total_planned_tokens']} tokens)"
    )
    print("\n### Suite A · Multi-Image Dynamic vs. Uniform Budget Allocation\n")
    print(report.to_markdown_suite_a())
    print("\n### Suite B · Cross-Layer Progressive Prefill Schedules\n")
    print(report.to_markdown_suite_b())
    print("\n### Suite C · Multiplicative Progressive Pruning x Sink-KIVI KV Co-Design\n")
    print(report.to_markdown_suite_c())
    return 0


def _cmd_bench_kernels(args: argparse.Namespace) -> int:
    from antares_lab.kernels.benchmark import (
        load_kernel_codesign_config,
        run_kernel_codesign_benchmark,
    )

    cfg = load_kernel_codesign_config(args.config)
    report = run_kernel_codesign_benchmark(
        cfg,
        device_override=args.device,
        generate_plots=not args.no_plots,
        base_dir=Path(args.root_dir) if args.root_dir else None,
    )
    hw = report.hardware
    sa = report.suite_a_meta
    sb = report.suite_b_meta
    sc = report.suite_c_meta
    print(
        f"Suite: {report.suite_name} | Device: {hw['device_name']} | "
        f"PyTorch {hw['torch_version']} ({hw['dtype']})"
    )
    print(
        f"Summary: Peak Scratch Cut={sa['max_scratch_memory_reduction']:.1f}x | "
        f"Equivalence={sb['total_equivalence_passed']}/{sb['total_equivalence_cases']} PASS | "
        f"Faults Rejected={sb['adversarial_faults_rejected']}/{sb['adversarial_faults_injected']} | "
        f"H100 4-bit={sc['h100_4bit_best_speedup']:.2f}x | "
        f"B200 2-bit={sc['b200_2bit_best_speedup']:.2f}x"
    )
    print("\n### Suite A · Zero-Materialization Sink-KIVI Decode\n")
    print(report.to_markdown_suite_a())
    print("\n### Suite B · Differential Equivalence & Adversarial Gate\n")
    print(report.to_markdown_suite_b())
    print("\n### Suite C · Verifier-Gated Arbor UCB1 Search & Roofline\n")
    print(report.to_markdown_suite_c())
    print(f"\n### Suite D · Live CUDA + Triton Probe: {report.suite_d_live_triton.get('status')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="antares-lab",
        description="Antares Lab — Model Optimization Research Lab CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print resolved compute device and PyTorch metadata.")
    p_info.add_argument(
        "--device", default="auto", help="Device preference (auto, cuda, mps, cpu)."
    )
    p_info.set_defaults(func=_cmd_info)

    p_bench = sub.add_parser("bench", help="Run a YAML-configured vision token pruning benchmark.")
    p_bench.add_argument(
        "--config",
        default="configs/local_mps.yaml",
        help="Path to YAML benchmark configuration.",
    )
    p_bench.add_argument(
        "--device", default=None, help="Override config device (auto/cuda/mps/cpu)."
    )
    p_bench.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_bench.add_argument("--root-dir", default=None, help="Output base directory (default: CWD).")
    p_bench.set_defaults(func=_cmd_bench)

    p_kv = sub.add_parser(
        "bench-kv",
        help="Run the Sink-Aware KV-cache quantization and DivMerge co-design benchmark.",
    )
    p_kv.add_argument(
        "--config",
        default="configs/kv_quant_local.yaml",
        help="Path to YAML KV-quantization benchmark configuration.",
    )
    p_kv.add_argument("--device", default=None, help="Override config device (auto/cuda/mps/cpu).")
    p_kv.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_kv.add_argument("--root-dir", default=None, help="Output base directory (default: CWD).")
    p_kv.set_defaults(func=_cmd_bench_kv)

    p_sparse = sub.add_parser(
        "bench-sparse",
        help="Run Native Sparse Attention (NSA) scaling, NIAH retrieval & Sink-KIVI co-design benchmark.",
    )
    p_sparse.add_argument(
        "--config",
        default="configs/sparse_attn_local.yaml",
        help="Path to YAML sparse-attention benchmark configuration.",
    )
    p_sparse.add_argument(
        "--device", default=None, help="Override config device (auto/cuda/mps/cpu)."
    )
    p_sparse.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_sparse.add_argument("--root-dir", default=None, help="Output base directory (default: CWD).")
    p_sparse.set_defaults(func=_cmd_bench_sparse)

    p_rec = sub.add_parser(
        "bench-rec",
        help="Run the end-to-end generative recommendation agent (RQ-VAE + Trie + GRPO) benchmark.",
    )
    p_rec.add_argument(
        "--config",
        default="configs/rec_agent_local.yaml",
        help="Path to YAML rec-agent benchmark configuration.",
    )
    p_rec.add_argument("--device", default=None, help="Override config device (auto/cuda/mps/cpu).")
    p_rec.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_rec.add_argument("--root-dir", default=None, help="Output base directory (default: CWD).")
    p_rec.set_defaults(func=_cmd_bench_rec)

    p_rec_scale = sub.add_parser(
        "bench-rec-scale",
        help=(
            "Run the million-scale CSR/Bitset Prefix-Trie, long-history Sink-KIVI serving, "
            "and ETEGRec joint alignment co-design benchmark."
        ),
    )
    p_rec_scale.add_argument(
        "--config",
        default="configs/rec_agent_scale_local.yaml",
        help="Path to YAML rec-agent scale co-design configuration.",
    )
    p_rec_scale.add_argument(
        "--device", default=None, help="Override config device (auto/cuda/mps/cpu)."
    )
    p_rec_scale.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_rec_scale.add_argument(
        "--root-dir", default=None, help="Output base directory (default: CWD)."
    )
    p_rec_scale.set_defaults(func=_cmd_bench_rec_scale)

    p_spec_tts = sub.add_parser(
        "bench-spec-tts",
        help=(
            "Run the SpecTTS Co-Design benchmark: Layer-Skip Self-Speculative Decoding "
            "x Neural PRM Test-Time Compute Scaling."
        ),
    )
    p_spec_tts.add_argument(
        "--config",
        default="configs/spec_tts_local.yaml",
        help="Path to YAML SpecTTS benchmark configuration.",
    )
    p_spec_tts.add_argument(
        "--device", default=None, help="Override config device (auto/cuda/mps/cpu)."
    )
    p_spec_tts.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_spec_tts.add_argument(
        "--root-dir", default=None, help="Output base directory (default: CWD)."
    )
    p_spec_tts.set_defaults(func=_cmd_bench_spec_tts)

    p_loop = sub.add_parser(
        "bench-loop",
        help=(
            "Run the GLM-5.4 Loop Transformer 48h empirical benchmark "
            "(Progressive Gated Depth x Hybrid Loop KV x Loop-Depth Self-Speculation)."
        ),
    )
    p_loop.add_argument(
        "--config",
        default="configs/glm54_loop_local.yaml",
        help="Path to YAML Loop Transformer benchmark configuration.",
    )
    p_loop.add_argument(
        "--device", default=None, help="Override config device (auto/cuda/mps/cpu)."
    )
    p_loop.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_loop.add_argument("--root-dir", default=None, help="Output base directory (default: CWD).")
    p_loop.set_defaults(func=_cmd_bench_loop)

    p_vlm_dyn = sub.add_parser(
        "bench-vlm-dynamic",
        help=(
            "Run the v0.6 Dynamic Multi-Slice Token Budgeting & Cross-Layer Progressive VLM "
            "Pruning benchmark (Dynamic vs. Uniform, Progressive TTFT/KV, and Sink-KIVI Co-Design)."
        ),
    )
    p_vlm_dyn.add_argument(
        "--config",
        default="configs/dynamic_progressive_local.yaml",
        help="Path to YAML dynamic progressive VLM pruning configuration.",
    )
    p_vlm_dyn.add_argument(
        "--device", default=None, help="Override config device (auto/cuda/mps/cpu)."
    )
    p_vlm_dyn.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_vlm_dyn.add_argument("--root-dir", default=None, help="Output base directory (default: CWD).")
    p_vlm_dyn.set_defaults(func=_cmd_bench_vlm_dynamic)

    p_kernels = sub.add_parser(
        "bench-kernels",
        help=(
            "Run the v0.7 AI-Driven HW/SW Kernel Co-Design benchmark "
            "(Zero-Materialization Sink-KIVI, Differential Equivalence & Arbor Search)."
        ),
    )
    p_kernels.add_argument(
        "--config",
        default="configs/kernel_codesign_local.yaml",
        help="Path to YAML HW/SW kernel co-design benchmark configuration.",
    )
    p_kernels.add_argument(
        "--device", default=None, help="Override config device (auto/cuda/mps/cpu)."
    )
    p_kernels.add_argument("--no-plots", action="store_true", help="Skip PNG chart generation.")
    p_kernels.add_argument("--root-dir", default=None, help="Output base directory (default: CWD).")
    p_kernels.set_defaults(func=_cmd_bench_kernels)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
