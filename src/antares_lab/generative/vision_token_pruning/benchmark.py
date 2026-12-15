"""Vision token pruning benchmark runner and publication-grade figure renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from antares_lab.core import (
    BenchmarkRecord,
    BenchmarkReport,
    collect_device_info,
    profile_callable,
    resolve_device,
    seed_everything,
)
from antares_lab.generative.vision_token_pruning.base import (
    BaseVisionTokenPruner,
    TokenBudget,
)
from antares_lab.generative.vision_token_pruning.strategies import build_pruner
from antares_lab.generative.vision_token_pruning.workload import (
    VLMPrefillStack,
    estimate_kv_cache_mb,
    evaluate_representation_fidelity,
    generate_structured_visual_scene,
)

STRATEGY_DISPLAY: dict[str, str] = {
    "uniform_stride": "UniformStride",
    "norm_saliency": "NormSaliency",
    "attention_saliency": "AttentionSaliency (FastV)",
    "div_merge": "DivMerge (Ours)",
}

STRATEGY_STYLE: dict[str, dict[str, Any]] = {
    "div_merge": {
        "color": "#2563EB",
        "marker": "o",
        "linestyle": "-",
        "linewidth": 2.6,
        "markersize": 8.0,
        "zorder": 5,
    },
    "attention_saliency": {
        "color": "#EA580C",
        "marker": "^",
        "linestyle": "--",
        "linewidth": 2.0,
        "markersize": 7.5,
        "zorder": 4,
    },
    "norm_saliency": {
        "color": "#7C3AED",
        "marker": "D",
        "linestyle": "-.",
        "linewidth": 1.9,
        "markersize": 6.5,
        "zorder": 3,
    },
    "uniform_stride": {
        "color": "#64748B",
        "marker": "s",
        "linestyle": ":",
        "linewidth": 2.0,
        "markersize": 6.5,
        "zorder": 2,
    },
}


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML benchmark configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Benchmark config not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config structure in {cfg_path}.")
    return data


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = dtype_name.strip().lower()
    if key not in mapping:
        raise ValueError(
            f"Unsupported dtype '{dtype_name}'. Expected float32, float16, or bfloat16."
        )
    dtype = mapping[key]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def _instantiate_pruner(name: str, cfg: dict[str, Any]) -> BaseVisionTokenPruner:
    if name == "div_merge":
        dm_cfg = cfg.get("div_merge", {})
        return build_pruner(
            name,
            saliency_weight=float(dm_cfg.get("saliency_weight", 0.55)),
            merge_threshold=float(dm_cfg.get("merge_threshold", 0.35)),
            merge_alpha=float(dm_cfg.get("merge_alpha", 1.0)),
            diversity_rounds=int(dm_cfg.get("diversity_rounds", 8)),
            density_weight=float(dm_cfg.get("density_weight", 0.30)),
        )
    return build_pruner(name)


def _run_e2e(
    pruner: BaseVisionTokenPruner,
    tokens: torch.Tensor,
    budget: TokenBudget,
    attention_scores: torch.Tensor,
    spatial_shape: tuple[int, int],
    stack: VLMPrefillStack,
    use_weights: bool,
) -> torch.Tensor:
    out = pruner.prune(
        tokens,
        budget,
        attention_scores=attention_scores,
        spatial_shape=spatial_shape,
    )
    return stack(out.tokens, token_weights=out.token_weights if use_weights else None)


def run_vision_pruning_benchmark(
    config: dict[str, Any],
    *,
    device_override: str | None = None,
    generate_plots: bool = True,
    root_dir: str | Path | None = None,
) -> BenchmarkReport:
    """Execute the full vision token pruning benchmark and optionally export JSON & figures."""
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    hw_cfg = config.get("hardware", {})
    device = resolve_device(device_override or str(hw_cfg.get("device", "auto")))
    dtype = _resolve_dtype(str(hw_cfg.get("dtype", "float16")), device)
    device_info = collect_device_info(device)

    model_cfg = config.get("model", {})
    num_layers = int(model_cfg.get("num_layers", 16))
    hidden_dim = int(model_cfg.get("hidden_dim", 1024))
    num_heads = int(model_cfg.get("num_heads", 16))
    num_kv_heads = int(model_cfg.get("num_kv_heads", 4))
    mlp_ratio = float(model_cfg.get("mlp_ratio", 4.0))
    head_dim = hidden_dim // num_heads

    wl_cfg = config.get("workload", {})
    batch_size = int(wl_cfg.get("batch_size", 1))
    grid_sizes = [int(g) for g in wl_cfg.get("grid_sizes", [24, 32])]
    num_probe_queries = int(wl_cfg.get("num_probe_queries", 24))
    keep_ratios = [float(r) for r in wl_cfg.get("keep_ratios", [1.0, 0.75, 0.50, 0.25])]

    strategies = [str(s) for s in config.get("strategies", list(STRATEGY_DISPLAY.keys()))]
    prof_cfg = config.get("profiling", {})
    warmup_runs = int(prof_cfg.get("warmup_runs", 6))
    timed_runs = int(prof_cfg.get("timed_runs", 20))

    bytes_per_elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4

    stack = (
        VLMPrefillStack(
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )

    pruners = {name: _instantiate_pruner(name, config) for name in strategies}
    records: list[BenchmarkRecord] = []

    with torch.inference_mode():
        for grid_size in grid_sizes:
            seq_len = grid_size * grid_size
            scene = generate_structured_visual_scene(
                batch_size=batch_size,
                grid_size=grid_size,
                hidden_dim=hidden_dim,
                num_probe_queries=num_probe_queries,
                seed=seed,
                device=device,
                dtype=dtype,
            )

            base_prefill_stats = profile_callable(
                lambda s=scene: stack(s.tokens),
                device,
                warmup=warmup_runs,
                repeats=timed_runs,
            )
            base_kv_mb = estimate_kv_cache_mb(
                batch_size=batch_size,
                num_tokens=seq_len,
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                num_kv_heads=num_kv_heads,
                num_heads=num_heads,
                bytes_per_element=bytes_per_elem,
            )

            for ratio in keep_ratios:
                budget = TokenBudget(keep_ratio=ratio)
                for strat_name in strategies:
                    pruner = pruners[strat_name]
                    if ratio >= 1.0:
                        records.append(
                            BenchmarkRecord(
                                strategy=strat_name,
                                seq_len=seq_len,
                                hidden_dim=hidden_dim,
                                keep_ratio=1.0,
                                kept_tokens=seq_len,
                                token_reduction_pct=0.0,
                                kv_cache_mb=base_kv_mb,
                                kv_cache_reduction_pct=0.0,
                                prune_median_ms=0.0,
                                prefill_median_ms=base_prefill_stats.median_ms,
                                e2e_median_ms=base_prefill_stats.median_ms,
                                e2e_p95_ms=base_prefill_stats.p95_ms,
                                prefill_speedup=1.0,
                                e2e_speedup=1.0,
                                pooled_cosine_sim=1.0,
                                query_attn_cosine_sim=1.0,
                                query_attn_rel_l2_err=0.0,
                                foreground_recall=1.0,
                                peak_memory_mb=base_prefill_stats.peak_memory_mb,
                            )
                        )
                        continue

                    out = pruner.prune(
                        scene.tokens,
                        budget,
                        attention_scores=scene.attention_scores,
                        spatial_shape=scene.spatial_shape,
                    )
                    kept_k = int(out.tokens.shape[1])
                    use_weights = strat_name == "div_merge"

                    prune_stats = profile_callable(
                        lambda p=pruner, s=scene, b=budget: p.prune(
                            s.tokens,
                            b,
                            attention_scores=s.attention_scores,
                            spatial_shape=s.spatial_shape,
                        ),
                        device,
                        warmup=warmup_runs,
                        repeats=timed_runs,
                    )
                    prefill_stats = profile_callable(
                        lambda o=out, uw=use_weights: stack(
                            o.tokens,
                            token_weights=o.token_weights if uw else None,
                        ),
                        device,
                        warmup=warmup_runs,
                        repeats=timed_runs,
                    )
                    e2e_stats = profile_callable(
                        lambda p=pruner, s=scene, b=budget, uw=use_weights: _run_e2e(
                            p, s.tokens, b, s.attention_scores, s.spatial_shape, stack, uw
                        ),
                        device,
                        warmup=warmup_runs,
                        repeats=timed_runs,
                    )

                    fidelity = evaluate_representation_fidelity(
                        scene.tokens,
                        out.tokens,
                        out.kept_indices,
                        out.token_weights,
                        scene.probe_queries,
                        scene.foreground_mask,
                        use_proportional_attention=use_weights,
                        head_dim=head_dim,
                    )

                    kv_mb = estimate_kv_cache_mb(
                        batch_size=batch_size,
                        num_tokens=kept_k,
                        num_layers=num_layers,
                        hidden_dim=hidden_dim,
                        num_kv_heads=num_kv_heads,
                        num_heads=num_heads,
                        bytes_per_element=bytes_per_elem,
                    )
                    kv_red_pct = (1.0 - kv_mb / base_kv_mb) * 100.0 if base_kv_mb > 0 else 0.0
                    prefill_speedup = base_prefill_stats.median_ms / max(
                        prefill_stats.median_ms, 1e-6
                    )
                    e2e_speedup = base_prefill_stats.median_ms / max(e2e_stats.median_ms, 1e-6)

                    records.append(
                        BenchmarkRecord(
                            strategy=strat_name,
                            seq_len=seq_len,
                            hidden_dim=hidden_dim,
                            keep_ratio=ratio,
                            kept_tokens=kept_k,
                            token_reduction_pct=(1.0 - kept_k / float(seq_len)) * 100.0,
                            kv_cache_mb=kv_mb,
                            kv_cache_reduction_pct=kv_red_pct,
                            prune_median_ms=prune_stats.median_ms,
                            prefill_median_ms=prefill_stats.median_ms,
                            e2e_median_ms=e2e_stats.median_ms,
                            e2e_p95_ms=e2e_stats.p95_ms,
                            prefill_speedup=prefill_speedup,
                            e2e_speedup=e2e_speedup,
                            pooled_cosine_sim=fidelity.pooled_cosine_sim,
                            query_attn_cosine_sim=fidelity.query_attn_cosine_sim,
                            query_attn_rel_l2_err=fidelity.query_attn_rel_l2_err,
                            foreground_recall=fidelity.foreground_recall,
                            peak_memory_mb=e2e_stats.peak_memory_mb,
                        )
                    )

    hw_meta = device_info.to_dict()
    hw_meta["dtype"] = str(dtype).replace("torch.", "")

    report = BenchmarkReport(
        suite_name=str(config.get("suite_name", "vision_pruning_benchmark")),
        hardware=hw_meta,
        config={
            "seed": seed,
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "mlp_ratio": mlp_ratio,
            "batch_size": batch_size,
            "grid_sizes": grid_sizes,
            "keep_ratios": keep_ratios,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "div_merge": config.get("div_merge", {}),
        },
        records=records,
    )

    out_cfg = config.get("outputs", {})
    base_dir = Path(root_dir) if root_dir is not None else Path.cwd()

    json_rel = out_cfg.get("json_path")
    if json_rel:
        report.save_json(base_dir / json_rel)

    if generate_plots:
        pareto_rel = out_cfg.get("pareto_chart_path")
        if pareto_rel:
            render_pareto_frontier_chart(report, base_dir / pareto_rel)

        retention_rel = out_cfg.get("retention_map_path")
        if retention_rel:
            ret_grid = int(out_cfg.get("retention_grid_size", 24))
            ret_ratio = float(out_cfg.get("retention_keep_ratio", 0.50))
            render_token_retention_map(
                config=config,
                output_path=base_dir / retention_rel,
                grid_size=ret_grid,
                keep_ratio=ret_ratio,
                seed=seed,
                hidden_dim=hidden_dim,
                head_dim=head_dim,
            )

    return report


def _setup_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "normal",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
        }
    )


def render_pareto_frontier_chart(report: BenchmarkReport, output_path: str | Path) -> Path:
    """Generate publication-grade 2-panel Pareto frontier & 75%-compression breakdown chart."""
    _setup_matplotlib_style()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    max_seq = max(r.seq_len for r in report.records)
    seq_records = [r for r in report.records if r.seq_len == max_seq]
    strategies_order = ["div_merge", "attention_saliency", "norm_saliency", "uniform_stride"]
    present_strats = [s for s in strategies_order if any(r.strategy == s for r in seq_records)]

    fig, (ax_pareto, ax_bars) = plt.subplots(
        1,
        2,
        figsize=(14.6, 6.0),
        dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24},
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ── Panel A: Speedup vs Multi-Query Cross-Attention Cosine Similarity ────────
    ax_pareto.set_facecolor("#F8FAFC")
    r25 = {r.strategy: r for r in seq_records if abs(r.keep_ratio - 0.25) < 1e-6}
    max_x = max(r.e2e_speedup for r in seq_records)
    min_y = min(r.query_attn_cosine_sim for r in seq_records)

    ax_pareto.axhspan(
        0.99,
        1.012,
        color="#DBEAFE",
        alpha=0.55,
        zorder=0,
        label="High-Fidelity Band (Cos ≥ 0.99)",
    )

    for strat in present_strats:
        pts = sorted(
            [r for r in seq_records if r.strategy == strat],
            key=lambda x: x.keep_ratio,
            reverse=True,
        )
        xs = [p.e2e_speedup for p in pts]
        ys = [p.query_attn_cosine_sim for p in pts]
        style = STRATEGY_STYLE[strat]
        ax_pareto.plot(
            xs,
            ys,
            label=STRATEGY_DISPLAY[strat],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            markersize=style["markersize"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.9,
            zorder=style["zorder"],
        )

    # Place all callout boxes in guaranteed open whitespace with zero crossed curves
    if "div_merge" in r25:
        dm = r25["div_merge"]
        ax_pareto.annotate(
            f"DivMerge @ 25% (-75% KV)\n"
            f"{dm.e2e_speedup:.2f}× E2E ({dm.prefill_speedup:.2f}× Prefill) · "
            f"Cos = {dm.query_attn_cosine_sim:.4f}",
            xy=(dm.e2e_speedup, dm.query_attn_cosine_sim),
            xytext=(1.02, 1.033),
            fontsize=8.1,
            fontweight="bold",
            color="#1E3A8A",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#EFF6FF",
                "edgecolor": "#2563EB",
                "lw": 1.15,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#2563EB",
                "lw": 1.35,
                "connectionstyle": "arc3,rad=-0.10",
            },
            zorder=10,
        )

    if "uniform_stride" in r25:
        uni = r25["uniform_stride"]
        ax_pareto.annotate(
            f"UniformStride @ 25%\nCos = {uni.query_attn_cosine_sim:.3f} · FG Recall = {uni.foreground_recall:.0%}",
            xy=(uni.e2e_speedup, uni.query_attn_cosine_sim),
            xytext=(max(2.65, uni.e2e_speedup - 1.05), 1.033),
            fontsize=7.9,
            color="#334155",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#F1F5F9",
                "edgecolor": "#64748B",
                "lw": 0.9,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#64748B",
                "lw": 1.1,
                "connectionstyle": "arc3,rad=-0.18",
            },
            zorder=9,
        )

    if "attention_saliency" in r25:
        att = r25["attention_saliency"]
        ax_pareto.annotate(
            f"AttentionSaliency @ 25%\nCos = {att.query_attn_cosine_sim:.3f} (global drift)",
            xy=(att.e2e_speedup, att.query_attn_cosine_sim),
            xytext=(max(2.24, att.e2e_speedup - 1.48), att.query_attn_cosine_sim + 0.010),
            fontsize=8.0,
            color="#9A3412",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#FFF7ED",
                "edgecolor": "#EA580C",
                "lw": 0.9,
            },
            arrowprops={"arrowstyle": "->", "color": "#EA580C", "lw": 1.1},
            zorder=9,
        )

    ax_pareto.set_ylim(max(0.0, min_y - 0.045), 1.072)
    ax_pareto.set_xlim(0.92, max_x + 0.30)
    ax_pareto.set_xlabel("Measured End-to-End Speedup (× vs. 100% Uncompressed Prefill)")
    ax_pareto.set_ylabel("Multi-Query Cross-Attention Cosine Similarity ↑")
    ax_pareto.set_title(
        f"A. Speedup–Fidelity Pareto Frontier (N={max_seq}, Keep: 100%→25%)",
        pad=10,
    )
    ax_pareto.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_pareto.spines["top"].set_visible(False)
    ax_pareto.spines["right"].set_visible(False)
    ax_pareto.legend(loc="lower left", fontsize=8.8, framealpha=0.96)

    # ── Panel B: 3-Metric Breakdown at 75% Compression (keep_ratio = 0.25) ──────
    ax_bars.set_facecolor("#F8FAFC")
    metrics_labels = [
        "Pooled Visual\nCosine Sim",
        "Query-Attention\nCosine Sim",
        "Foreground\nDetail Recall",
    ]
    x_pos = np.arange(len(metrics_labels))
    bar_w = 0.19
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(present_strats))

    for idx, strat in enumerate(present_strats):
        rec = r25.get(strat)
        if rec is None:
            continue
        vals = [rec.pooled_cosine_sim, rec.query_attn_cosine_sim, rec.foreground_recall]
        style = STRATEGY_STYLE[strat]
        bars = ax_bars.bar(
            x_pos + offsets[idx],
            vals,
            width=bar_w,
            label=STRATEGY_DISPLAY[strat],
            color=style["color"],
            edgecolor="#FFFFFF",
            linewidth=0.8,
            alpha=0.95 if strat == "div_merge" else 0.82,
            zorder=3,
        )
        for bar, val in zip(bars, vals, strict=True):
            label_txt = f"{val:.3f}" if val < 0.9995 else "1.000"
            ax_bars.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.018,
                label_txt,
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold" if strat == "div_merge" else "normal",
                color="#1E3A8A" if strat == "div_merge" else "#334155",
            )

    ax_bars.set_xticks(x_pos)
    ax_bars.set_xticklabels(metrics_labels, fontsize=9.5)
    ax_bars.set_ylim(0.0, 1.26)
    ax_bars.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_bars.set_ylabel("Score (Higher is Better ↑)")
    ax_bars.set_title(
        f"B. Fidelity Breakdown at 75% Pruning (N={max_seq} → {max_seq // 4} Tokens)",
        pad=10,
    )
    ax_bars.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_bars.spines["top"].set_visible(False)
    ax_bars.spines["right"].set_visible(False)
    ax_bars.legend(loc="upper center", fontsize=8.4, ncol=2, framealpha=0.96)

    hw = report.hardware
    cfg = report.config
    fig.suptitle(
        "Antares Lab · Training-Free Multimodal Vision Token Pruning & Residual Merging",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.982,
    )
    footer = (
        f"Real Measured Benchmark · {hw.get('device_name')} · PyTorch {hw.get('torch_version')} · "
        f"{hw.get('dtype')} · {cfg.get('num_layers')}-Layer D={cfg.get('hidden_dim')} VLM Prefill · "
        f"Warmup={cfg.get('warmup_runs')}, Timed={cfg.get('timed_runs')} · Seed={cfg.get('seed')}"
    )
    fig.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.5, color="#475569")

    fig.subplots_adjust(left=0.065, right=0.98, top=0.83, bottom=0.145)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def render_token_retention_map(
    *,
    config: dict[str, Any],
    output_path: str | Path,
    grid_size: int = 24,
    keep_ratio: float = 0.50,
    seed: int = 42,
    hidden_dim: int = 1024,
    head_dim: int = 64,
) -> Path:
    """Generate 4-panel 2D spatial patch retention & residual merge heatmap (24x24 = 576)."""
    _setup_matplotlib_style()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scene = generate_structured_visual_scene(
        batch_size=1,
        grid_size=grid_size,
        hidden_dim=hidden_dim,
        num_probe_queries=24,
        seed=seed,
        device="cpu",
        dtype=torch.float32,
    )
    budget = TokenBudget(keep_ratio=keep_ratio)
    seq_len = grid_size * grid_size
    kept_k = budget.resolve_num_tokens(seq_len)

    pruner_keys = ["uniform_stride", "attention_saliency", "div_merge"]
    outputs = {}
    fidelities = {}
    for key in pruner_keys:
        pruner = _instantiate_pruner(key, config)
        out = pruner.prune(
            scene.tokens,
            budget,
            attention_scores=scene.attention_scores,
            spatial_shape=scene.spatial_shape,
        )
        fid = evaluate_representation_fidelity(
            scene.tokens,
            out.tokens,
            out.kept_indices,
            out.token_weights,
            scene.probe_queries,
            scene.foreground_mask,
            use_proportional_attention=(key == "div_merge"),
            head_dim=head_dim,
        )
        outputs[key] = out
        fidelities[key] = fid

    patch_px = scene.rgb_preview.shape[0] // grid_size
    base_rgb = scene.rgb_preview.astype(np.float32) / 255.0

    def _compose_panel_image(strategy_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = outputs[strategy_key]
        kept_idx = out.kept_indices[0].numpy()
        weights = out.token_weights[0].numpy()
        merge_map = out.merge_map[0].numpy() if out.merge_map is not None else None

        kept_grid = np.zeros((grid_size, grid_size), dtype=bool)
        weight_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
        for anchor_i, tok_idx in enumerate(kept_idx):
            r, c = divmod(int(tok_idx), grid_size)
            kept_grid[r, c] = True
            weight_grid[r, c] = float(weights[anchor_i])

        canvas = np.zeros_like(base_rgb)
        for r in range(grid_size):
            for c in range(grid_size):
                y0, y1 = r * patch_px, (r + 1) * patch_px
                x0, x1 = c * patch_px, (c + 1) * patch_px
                flat_i = r * grid_size + c
                patch = base_rgb[y0:y1, x0:x1]
                if kept_grid[r, c]:
                    canvas[y0:y1, x0:x1] = patch
                elif merge_map is not None and merge_map[flat_i] >= 0:
                    sky = np.array([0.74, 0.90, 0.99], dtype=np.float32)
                    canvas[y0:y1, x0:x1] = 0.30 * patch + 0.70 * sky
                else:
                    gray = np.array([0.92, 0.94, 0.96], dtype=np.float32)
                    canvas[y0:y1, x0:x1] = 0.16 * patch + 0.84 * gray
        return np.clip(canvas, 0.0, 1.0), kept_grid, weight_grid

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(15.6, 5.0),
        dpi=300,
        gridspec_kw={"wspace": 0.10},
    )
    fig.patch.set_facecolor("#FFFFFF")

    ax0 = axes[0]
    ax0.imshow(base_rgb, interpolation="nearest")
    ax0.set_title(
        f"Original Input\n{seq_len} Tokens ({grid_size}×{grid_size}, 100%)",
        fontsize=10.3,
        pad=8,
    )

    for g in range(1, grid_size):
        pos = g * patch_px - 0.5
        ax0.axhline(pos, color="#94A3B8", lw=0.25, alpha=0.45)
        ax0.axvline(pos, color="#94A3B8", lw=0.25, alpha=0.45)

    tag_style = {
        "boxstyle": "round,pad=0.22",
        "facecolor": "#FFFFFF",
        "edgecolor": "#CBD5E1",
        "alpha": 0.92,
        "lw": 0.7,
    }
    span = grid_size * patch_px
    ax0.text(
        0.46 * span,
        0.10 * span,
        "Title Banner",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#0F172A",
        bbox=tag_style,
    )
    ax0.text(
        0.26 * span,
        0.41 * span,
        "Primary\nChart",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#1E3A8A",
        bbox=tag_style,
    )
    ax0.text(
        0.72 * span,
        0.40 * span,
        "Dense\nOCR Text",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#334155",
        bbox=tag_style,
    )
    ax0.text(
        0.17 * span,
        0.80 * span,
        "Badge",
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color="#92400E",
        bbox=tag_style,
    )
    ax0.text(
        0.73 * span,
        0.79 * span,
        "KPI Card",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color="#115E59",
        bbox=tag_style,
    )

    panel_specs = [
        ("uniform_stride", f"UniformStride ({int(keep_ratio * 100)}%)", "#64748B"),
        ("attention_saliency", f"AttentionSaliency ({int(keep_ratio * 100)}%)", "#EA580C"),
        ("div_merge", f"DivMerge ({int(keep_ratio * 100)}% + Merge)", "#2563EB"),
    ]

    for ax, (key, title, accent) in zip(axes[1:], panel_specs, strict=True):
        img, kept_grid, weight_grid = _compose_panel_image(key)
        ax.imshow(img, interpolation="nearest")

        for g in range(1, grid_size):
            pos = g * patch_px - 0.5
            ax.axhline(pos, color="#CBD5E1", lw=0.25, alpha=0.45)
            ax.axvline(pos, color="#CBD5E1", lw=0.25, alpha=0.45)

        for r in range(grid_size):
            for c in range(grid_size):
                if kept_grid[r, c]:
                    rect = mpatches.Rectangle(
                        (c * patch_px + 0.5, r * patch_px + 0.5),
                        patch_px - 1.0,
                        patch_px - 1.0,
                        fill=False,
                        edgecolor=accent,
                        linewidth=0.65,
                        alpha=0.80,
                    )
                    ax.add_patch(rect)
                    if key == "div_merge" and weight_grid[r, c] > 2.5:
                        cx = (c + 0.5) * patch_px
                        cy = (r + 0.5) * patch_px
                        radius = min(patch_px * 0.44, 2.5 + 1.05 * np.log1p(weight_grid[r, c]))
                        circ = mpatches.Circle(
                            (cx, cy),
                            radius=radius,
                            facecolor="#2563EB",
                            edgecolor="#FFFFFF",
                            linewidth=0.85,
                            alpha=0.92,
                            zorder=6,
                        )
                        ax.add_patch(circ)

        fid = fidelities[key]
        merged_avg = round(outputs[key].stats.get("merged_tokens_avg", 0.0))
        if key == "div_merge":
            sub = (
                f"FG Recall: {fid.foreground_recall:.0%} · Pool Cos: {fid.pooled_cosine_sim:.3f} · "
                f"{merged_avg} Merged"
            )
        else:
            sub = f"FG Recall: {fid.foreground_recall:.0%} · Pool Cos: {fid.pooled_cosine_sim:.3f}"
        ax.set_title(
            f"{title}\n{sub}",
            fontsize=9.5,
            pad=8,
            color="#1E3A8A" if key == "div_merge" else "#0F172A",
        )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(1.1)

    legend_handles = [
        mpatches.Patch(
            facecolor="#2563EB",
            edgecolor="#1E3A8A",
            label="Kept Visual Anchor (Full Patch)",
        ),
        mpatches.Patch(
            facecolor="#BAE6FD",
            edgecolor="#38BDF8",
            label="Pruned & Residual-Merged into Anchor (DivMerge)",
        ),
        mpatches.Patch(
            facecolor="#E2E8F0",
            edgecolor="#CBD5E1",
            label="Dropped Token (Information Lost)",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#2563EB",
            markeredgecolor="#FFFFFF",
            markersize=8,
            label="High-Mass Anchor (Absorbed Background Cluster)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=8.5,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.025),
    )

    fig.suptitle(
        f"2D Spatial Patch Retention & Residual Merge Map "
        f"({grid_size}×{grid_size} = {seq_len} → {kept_k} Tokens, {int(keep_ratio * 100)}% Budget)",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.81, bottom=0.14)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
