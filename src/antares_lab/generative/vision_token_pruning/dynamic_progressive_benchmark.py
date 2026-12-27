"""Empirical benchmark & 300-DPI chart suite for Sprint 4 Dynamic Multi-Slice & Progressive Pruning.

Evaluates three coupled multimodal efficiency axes:
  - Suite A: Heterogeneous Multi-Image Dynamic Budget Allocation vs. Uniform Slice Budgets
    across global keep ratios (measuring foreground recall, query cross-attention fidelity,
    relative L2 error, per-slice entropy reallocation, and allocation/pruning latency).
  - Suite B: Cross-Layer Progressive Prefill Schedules (Dense vs. Single-Shot Early vs.
    PyramidDrop Uniform/Dynamic vs. Hybrid Dynamic + Pyramid) on a real multi-layer
    ``ProgressiveVLMPrefillStack`` measuring synchronized wall-clock TTFT speedup, exact
    layer-averaged visual KV footprint, analytical FLOPs reduction, end-to-end foreground
    recall, text-suffix representation fidelity, and cumulative token mass conservation.
  - Suite C: Multiplicative Co-Design combining Cross-Layer Progressive Pruning with
    ``Sink-KIVI`` 4-bit / 2-bit asymmetric KV quantization on projected multi-head K/V
    states, quantifying total visual KV compression alongside decode attention fidelity.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from antares_lab.core import (
    collect_device_info,
    resolve_device,
    seed_everything,
    synchronize_device,
)
from antares_lab.generative.vision_token_pruning.dynamic_budget import (
    DynamicBudgetConfig,
    EntropyDynamicBudgetAllocator,
    MultiSliceVisionPruner,
    MultiSliceVisualWorkload,
    generate_multi_image_workload,
    plan_dynamic_image_slices,
)
from antares_lab.generative.vision_token_pruning.progressive_scheduler import (
    ProgressiveScheduleConfig,
    ProgressiveVLMPrefillStack,
    build_progressive_schedule,
)
from antares_lab.generative.vision_token_pruning.strategies import (
    AttentionSaliencyPruner,
    DivMergePruner,
    UniformStridePruner,
)
from antares_lab.generative.vision_token_pruning.workload import (
    estimate_kv_cache_mb,
    evaluate_representation_fidelity,
)

SUITE_A_METHOD_LABELS: dict[str, str] = {
    "uniform_stride": "Uniform Budget + Stride",
    "uniform_attention": "Uniform Budget + Attn",
    "uniform_divmerge": "Uniform Budget + DivMerge",
    "dynamic_attention": "Dynamic Budget + Attn",
    "dynamic_divmerge": "Dynamic Budget + DivMerge",
}

SUITE_B_SCHEDULE_LABELS: dict[str, str] = {
    "dense": "Dense Unpruned (100%)",
    "single_shot_attn": "FastV Single-Shot (Attn)",
    "pyramid_drop_flat": "PyramidDrop (Flat DivMerge)",
    "pyramid_drop_dynamic": "PyramidDrop (Dynamic Slices)",
    "hybrid_dynamic_pyramid": "Hybrid Dynamic + Pyramid",
}

SLICE_ROLE_LABELS: dict[str, str] = {
    "dense_document": "Dense Doc\n(OCR/Chart)",
    "sparse_slide": "Sparse Slide\n(Low-Entropy)",
    "duplicate_frame": "Dup Frame\n(Redundant)",
    "dense_code": "Dense Code\n(High-Detail)",
}


@dataclass(frozen=True)
class DynamicBudgetSweepRecord:
    """One measured operating point in Suite A (Multi-Image Dynamic vs. Uniform Allocation)."""

    method: str
    display_name: str
    keep_ratio: float
    total_original_tokens: int
    kept_tokens: int
    foreground_recall: float
    query_attn_cosine_sim: float
    query_attn_rel_l2_err: float
    pooled_cosine_sim: float
    alloc_prune_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "display_name": self.display_name,
            "keep_ratio": round(self.keep_ratio, 3),
            "total_original_tokens": self.total_original_tokens,
            "kept_tokens": self.kept_tokens,
            "foreground_recall": round(self.foreground_recall, 5),
            "query_attn_cosine_sim": round(self.query_attn_cosine_sim, 5),
            "query_attn_rel_l2_err": round(self.query_attn_rel_l2_err, 5),
            "pooled_cosine_sim": round(self.pooled_cosine_sim, 5),
            "alloc_prune_ms": round(self.alloc_prune_ms, 3),
        }


@dataclass(frozen=True)
class SliceAllocationBreakdownRecord:
    """Per-slice complexity and Uniform vs. Dynamic budget allocation at reference keep ratio."""

    slice_id: str
    slice_role: str
    num_tokens: int
    spectral_entropy: float
    spatial_variation: float
    inter_slice_novelty: float
    query_relevance: float
    complexity_score: float
    uniform_tokens: int
    dynamic_tokens: int
    uniform_keep_ratio: float
    dynamic_keep_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "slice_role": self.slice_role,
            "num_tokens": self.num_tokens,
            "spectral_entropy": round(self.spectral_entropy, 4),
            "spatial_variation": round(self.spatial_variation, 4),
            "inter_slice_novelty": round(self.inter_slice_novelty, 4),
            "query_relevance": round(self.query_relevance, 4),
            "complexity_score": round(self.complexity_score, 4),
            "uniform_tokens": self.uniform_tokens,
            "dynamic_tokens": self.dynamic_tokens,
            "uniform_keep_ratio": round(self.uniform_keep_ratio, 4),
            "dynamic_keep_ratio": round(self.dynamic_keep_ratio, 4),
        }


@dataclass(frozen=True)
class ProgressiveScheduleRecord:
    """One measured schedule x keep-ratio point in Suite B (Cross-Layer Progressive Prefill)."""

    schedule_key: str
    display_name: str
    final_keep_ratio: float
    avg_visual_tokens_per_layer: float
    final_visual_tokens: int
    ttft_median_ms: float
    ttft_p95_ms: float
    ttft_speedup: float
    kv_cache_mb: float
    kv_reduction_pct: float
    prefill_flops_ratio: float
    flops_speedup: float
    final_foreground_recall: float
    text_suffix_cosine_sim: float
    text_suffix_rel_l2_err: float
    retained_token_mass_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule_key": self.schedule_key,
            "display_name": self.display_name,
            "final_keep_ratio": round(self.final_keep_ratio, 3),
            "avg_visual_tokens_per_layer": round(self.avg_visual_tokens_per_layer, 2),
            "final_visual_tokens": self.final_visual_tokens,
            "ttft_median_ms": round(self.ttft_median_ms, 3),
            "ttft_p95_ms": round(self.ttft_p95_ms, 3),
            "ttft_speedup": round(self.ttft_speedup, 3),
            "kv_cache_mb": round(self.kv_cache_mb, 3),
            "kv_reduction_pct": round(self.kv_reduction_pct, 2),
            "prefill_flops_ratio": round(self.prefill_flops_ratio, 4),
            "flops_speedup": round(self.flops_speedup, 3),
            "final_foreground_recall": round(self.final_foreground_recall, 5),
            "text_suffix_cosine_sim": round(self.text_suffix_cosine_sim, 6),
            "text_suffix_rel_l2_err": round(self.text_suffix_rel_l2_err, 6),
            "retained_token_mass_ratio": round(self.retained_token_mass_ratio, 5),
        }


@dataclass(frozen=True)
class CoDesignKVRecord:
    """One operating point in Suite C (Progressive Pruning x Sink-KIVI Joint KV Co-Design)."""

    label: str
    short_label: str
    schedule_key: str
    final_keep_ratio: float
    quant_method: str
    quant_bits: int
    avg_total_tokens_per_layer: float
    effective_bits: float
    total_kv_mb: float
    kv_reduction_pct: float
    total_kv_compression_ratio: float
    decode_attn_cosine_sim: float
    decode_attn_rel_l2_err: float
    final_foreground_recall: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "short_label": self.short_label,
            "schedule_key": self.schedule_key,
            "final_keep_ratio": round(self.final_keep_ratio, 3),
            "quant_method": self.quant_method,
            "quant_bits": self.quant_bits,
            "avg_total_tokens_per_layer": round(self.avg_total_tokens_per_layer, 2),
            "effective_bits": round(self.effective_bits, 3),
            "total_kv_mb": round(self.total_kv_mb, 3),
            "kv_reduction_pct": round(self.kv_reduction_pct, 2),
            "total_kv_compression_ratio": round(self.total_kv_compression_ratio, 3),
            "decode_attn_cosine_sim": round(self.decode_attn_cosine_sim, 6),
            "decode_attn_rel_l2_err": round(self.decode_attn_rel_l2_err, 6),
            "final_foreground_recall": round(self.final_foreground_recall, 5),
        }


@dataclass
class DynamicProgressiveBenchmarkReport:
    """Complete structured report for Sprint 4 Dynamic Multi-Slice & Progressive VLM Pruning."""

    suite_name: str
    hardware: dict[str, Any]
    config: dict[str, Any]
    timings_sec: dict[str, float]
    tiling_plan_summary: dict[str, Any]
    suite_a_meta: dict[str, Any]
    suite_a_sweep: list[DynamicBudgetSweepRecord]
    suite_a_breakdown: list[SliceAllocationBreakdownRecord]
    suite_b_meta: dict[str, Any]
    suite_b_progressive: list[ProgressiveScheduleRecord]
    suite_c_meta: dict[str, Any]
    suite_c_codesign: list[CoDesignKVRecord]
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "timestamp_utc": self.timestamp_utc,
            "hardware": self.hardware,
            "timings_sec": {k: round(v, 3) for k, v in self.timings_sec.items()},
            "tiling_plan_summary": self.tiling_plan_summary,
            "suite_a_meta": self.suite_a_meta,
            "suite_a_sweep": [r.to_dict() for r in self.suite_a_sweep],
            "suite_a_breakdown": [r.to_dict() for r in self.suite_a_breakdown],
            "suite_b_meta": self.suite_b_meta,
            "suite_b_progressive": [r.to_dict() for r in self.suite_b_progressive],
            "suite_c_meta": self.suite_c_meta,
            "suite_c_codesign": [r.to_dict() for r in self.suite_c_codesign],
            "config": self.config,
        }

    def to_markdown_suite_a(self) -> str:
        header = (
            "| Method | Keep | Kept / Orig | FG Recall | Query Cos | Query Rel L2 | Latency (ms) |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        rows = [
            f"| {r.display_name} | {r.keep_ratio * 100:.0f}% | "
            f"{r.kept_tokens}/{r.total_original_tokens} | "
            f"{r.foreground_recall * 100:.1f}% | {r.query_attn_cosine_sim:.4f} | "
            f"{r.query_attn_rel_l2_err:.4f} | {r.alloc_prune_ms:.2f} |"
            for r in self.suite_a_sweep
        ]
        return "\n".join([header, *rows])

    def to_markdown_suite_b(self) -> str:
        header = (
            "| Schedule | Final Keep | Avg Vis/Layer | TTFT (ms) | Speedup | "
            "KV (MiB) | KV Saved | FLOPs Speedup | FG Recall | Suffix Cos |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        rows = [
            f"| {r.display_name} | {r.final_keep_ratio * 100:.0f}% | "
            f"{r.avg_visual_tokens_per_layer:.1f} | {r.ttft_median_ms:.2f} | "
            f"{r.ttft_speedup:.2f}x | {r.kv_cache_mb:.2f} | {r.kv_reduction_pct:.1f}% | "
            f"{r.flops_speedup:.2f}x | {r.final_foreground_recall * 100:.1f}% | "
            f"{r.text_suffix_cosine_sim:.5f} |"
            for r in self.suite_b_progressive
        ]
        return "\n".join([header, *rows])

    def to_markdown_suite_c(self) -> str:
        header = (
            "| Co-Design Point | Quant | Avg Tokens/L | Eff. Bits | Total KV (MiB) | "
            "Total KV Comp. | Decode Attn Cos | Decode Rel L2 | FG Recall |\n"
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        rows = [
            f"| {r.label} | {r.quant_bits}-bit | {r.avg_total_tokens_per_layer:.1f} | "
            f"{r.effective_bits:.2f} | {r.total_kv_mb:.2f} | "
            f"{r.total_kv_compression_ratio:.2f}x | {r.decode_attn_cosine_sim:.5f} | "
            f"{r.decode_attn_rel_l2_err:.5f} | {r.final_foreground_recall * 100:.1f}% |"
            for r in self.suite_c_codesign
        ]
        return "\n".join([header, *rows])


def load_dynamic_progressive_config(path: str | Path) -> dict[str, Any]:
    """Load YAML benchmark configuration."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}.")
    return data


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    key = name.strip().lower()
    if key in ("fp16", "float16"):
        if device.type == "cpu":
            return torch.float32
        return torch.float16
    if key in ("bf16", "bfloat16"):
        if device.type == "cpu":
            return torch.float32
        return torch.bfloat16
    return torch.float32


def _init_realistic_vlm_stack(
    num_layers: int,
    hidden_dim: int,
    num_heads: int,
    mlp_ratio: float,
    *,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> ProgressiveVLMPrefillStack:
    """Create a depth-scaled Pre-Norm VLM stack with realistic Q/K semantic alignment.

    Residual output projections (``out_proj`` and ``down_proj``) follow GPT/Qwen
    ``1 / sqrt(2 * L)`` variance scaling so activations stay well-conditioned across
    layers without artificial blow-up, and the first Q/K heads preserve a clean
    identity-aligned subspace so text-suffix queries attend strongly to matching visual
    foreground patches (reflecting trained multimodal alignment).
    """
    seed_everything(seed)
    stack = ProgressiveVLMPrefillStack(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
    )
    resid_scale = 1.0 / math.sqrt(2.0 * max(num_layers, 1))
    with torch.no_grad():
        eye_d = torch.eye(hidden_dim, dtype=torch.float32)
        for block in stack.layers:
            # Blend 55% identity-aligned Q/K with 45% orthogonal random projection so
            # text-to-vision cross-attention carries strong, non-degenerate semantic signal.
            nn.init.normal_(block.qkv.weight, mean=0.0, std=0.02)
            block.qkv.weight[:hidden_dim].mul_(0.45).add_(0.55 * eye_d)
            block.qkv.weight[hidden_dim : 2 * hidden_dim].mul_(0.45).add_(0.55 * eye_d)
            block.qkv.weight[2 * hidden_dim :].mul_(0.50).add_(0.35 * eye_d)
            nn.init.normal_(block.out_proj.weight, mean=0.0, std=0.02 * resid_scale)
            nn.init.normal_(block.gate_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.up_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.down_proj.weight, mean=0.0, std=0.02 * resid_scale)

    return stack.to(device=device, dtype=dtype).eval()


def _build_text_context(
    workload: MultiSliceVisualWorkload,
    *,
    num_prefix: int,
    num_suffix: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct realistic text prefix (system/bos) and foreground-grounded text suffix."""
    b, _, d = workload.tokens.shape
    device = workload.tokens.device
    dtype = workload.tokens.dtype
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)

    # Prefix tokens (system prompt / BOS anchor) with slightly elevated norm for sink behavior
    prefix = F.normalize(torch.randn((b, num_prefix, d), generator=gen), p=2, dim=-1) * 1.4
    if num_prefix > 0:
        prefix[:, 0, :] *= 2.2  # Realistic BOS attention sink

    # Suffix tokens grounded in the workload's multi-region foreground probe queries
    q_norm = F.normalize(workload.probe_queries.float().cpu(), p=2, dim=-1)
    q_count = int(q_norm.shape[1])
    suffix_rows: list[torch.Tensor] = []
    for idx in range(num_suffix):
        base_q = q_norm[:, idx % q_count, :]
        jitter = 0.12 * F.normalize(torch.randn((b, d), generator=gen), p=2, dim=-1)
        suffix_rows.append(F.normalize(base_q + jitter, p=2, dim=-1) * 1.6)
    suffix = torch.stack(suffix_rows, dim=1)

    return prefix.to(device=device, dtype=dtype), suffix.to(device=device, dtype=dtype)


def _run_tiling_plan_check(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify Qwen2.5-VL native-resolution grid & high-res tiling plan on mixed resolutions."""
    tiling_cfg = cfg.get("tiling_probe", {})
    raw_sizes = tiling_cfg.get(
        "image_sizes_px",
        [[1120, 1120], [720, 1280], [2160, 3840], [560, 560]],
    )
    image_sizes = [(int(h), int(w)) for h, w in raw_sizes]
    tile_max_tokens = int(tiling_cfg.get("tile_max_tokens", 576))
    specs = plan_dynamic_image_slices(
        image_sizes,
        patch_size=14,
        merge_size=2,
        tile_max_tokens=tile_max_tokens,
        include_thumbnail=True,
        thumbnail_grid=(8, 8),
    )
    return {
        "input_images": len(image_sizes),
        "input_resolutions_px": [f"{h}x{w}" for h, w in image_sizes],
        "tile_max_tokens": tile_max_tokens,
        "planned_slices": len(specs),
        "total_planned_tokens": sum(s.num_tokens for s in specs),
        "thumbnail_slices": sum(1 for s in specs if s.is_thumbnail),
        "slice_shapes": [
            {"id": s.slice_id, "grid": list(s.spatial_shape), "tokens": s.num_tokens} for s in specs
        ],
    }


def _run_suite_a_dynamic_budget(
    cfg: dict[str, Any],
    workload: MultiSliceVisualWorkload,
    device: torch.device,
) -> tuple[dict[str, Any], list[DynamicBudgetSweepRecord], list[SliceAllocationBreakdownRecord]]:
    """Suite A: Compare Uniform vs. Entropy-Aware Dynamic Multi-Slice Budget Allocation."""
    sa = cfg.get("suite_a", {})
    keep_ratios = [float(r) for r in sa.get("keep_ratios", [0.15, 0.25, 0.35, 0.50, 0.70])]
    ref_keep = float(sa.get("reference_keep_ratio", 0.35))
    head_dim = int(cfg.get("suite_b", {}).get("hidden_dim", 768)) // int(
        cfg.get("suite_b", {}).get("num_heads", 12)
    )
    total_orig = int(workload.tokens.shape[1])

    alloc_uniform = EntropyDynamicBudgetAllocator.uniform()
    alloc_dynamic = EntropyDynamicBudgetAllocator(DynamicBudgetConfig())

    method_runners: list[tuple[str, MultiSliceVisionPruner, bool]] = [
        ("uniform_stride", MultiSliceVisionPruner(UniformStridePruner(), alloc_uniform), False),
        (
            "uniform_attention",
            MultiSliceVisionPruner(AttentionSaliencyPruner(), alloc_uniform),
            False,
        ),
        ("uniform_divmerge", MultiSliceVisionPruner(DivMergePruner(), alloc_uniform), True),
        (
            "dynamic_attention",
            MultiSliceVisionPruner(AttentionSaliencyPruner(), alloc_dynamic),
            False,
        ),
        ("dynamic_divmerge", MultiSliceVisionPruner(DivMergePruner(), alloc_dynamic), True),
    ]

    # Warmup each pruner path once to exclude one-time backend shader/JIT compilation from latency
    warm_k = max(len(workload.slices), round(total_orig * keep_ratios[0]))
    for _, runner, _ in method_runners:
        _ = runner.prune_slices(
            workload.tokens,
            workload.slices,
            warm_k,
            attention_scores=workload.attention_scores,
            query_embeddings=workload.probe_queries,
        )
    synchronize_device(device)

    sweep_records: list[DynamicBudgetSweepRecord] = []
    for keep_r in keep_ratios:
        k_total = max(len(workload.slices), round(total_orig * keep_r))
        for method_key, runner, use_prop in method_runners:
            synchronize_device(device)
            t0 = time.perf_counter()
            ms_out = runner.prune_slices(
                workload.tokens,
                workload.slices,
                k_total,
                attention_scores=workload.attention_scores,
                query_embeddings=workload.probe_queries,
            )
            synchronize_device(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            p_out = ms_out.pruning_output
            fid = evaluate_representation_fidelity(
                workload.tokens,
                p_out.tokens,
                p_out.kept_indices,
                p_out.token_weights,
                workload.probe_queries,
                workload.foreground_mask,
                use_proportional_attention=use_prop,
                head_dim=head_dim,
            )
            sweep_records.append(
                DynamicBudgetSweepRecord(
                    method=method_key,
                    display_name=SUITE_A_METHOD_LABELS[method_key],
                    keep_ratio=keep_r,
                    total_original_tokens=total_orig,
                    kept_tokens=int(p_out.tokens.shape[1]),
                    foreground_recall=fid.foreground_recall,
                    query_attn_cosine_sim=fid.query_attn_cosine_sim,
                    query_attn_rel_l2_err=fid.query_attn_rel_l2_err,
                    pooled_cosine_sim=fid.pooled_cosine_sim,
                    alloc_prune_ms=elapsed_ms,
                )
            )

    # Detailed per-slice allocation breakdown at reference keep ratio
    k_ref = max(len(workload.slices), round(total_orig * ref_keep))
    uni_alloc = alloc_uniform.allocate(
        workload.tokens,
        workload.slices,
        k_ref,
        attention_scores=workload.attention_scores,
        query_embeddings=workload.probe_queries,
    )
    dyn_alloc = alloc_dynamic.allocate(
        workload.tokens,
        workload.slices,
        k_ref,
        attention_scores=workload.attention_scores,
        query_embeddings=workload.probe_queries,
    )

    breakdown: list[SliceAllocationBreakdownRecord] = []
    for role, u_m, d_m in zip(
        workload.slice_roles, uni_alloc.slice_metrics, dyn_alloc.slice_metrics, strict=True
    ):
        breakdown.append(
            SliceAllocationBreakdownRecord(
                slice_id=d_m.slice_id,
                slice_role=role,
                num_tokens=d_m.num_tokens,
                spectral_entropy=d_m.spectral_entropy,
                spatial_variation=d_m.spatial_variation,
                inter_slice_novelty=d_m.inter_slice_novelty,
                query_relevance=d_m.query_relevance,
                complexity_score=d_m.complexity_score,
                uniform_tokens=u_m.allocated_tokens,
                dynamic_tokens=d_m.allocated_tokens,
                uniform_keep_ratio=u_m.keep_ratio,
                dynamic_keep_ratio=d_m.keep_ratio,
            )
        )

    # Compute headline delta at reference_keep_ratio
    dyn_ref = next(
        (
            r
            for r in sweep_records
            if r.method == "dynamic_divmerge" and abs(r.keep_ratio - ref_keep) < 1e-6
        ),
        sweep_records[-1],
    )
    uni_ref = next(
        (
            r
            for r in sweep_records
            if r.method == "uniform_divmerge" and abs(r.keep_ratio - ref_keep) < 1e-6
        ),
        sweep_records[0],
    )

    meta = {
        "total_original_tokens": total_orig,
        "num_slices": len(workload.slices),
        "foreground_tokens": int(workload.foreground_mask.sum().item()),
        "foreground_ratio": round(float(workload.foreground_mask.float().mean().item()), 4),
        "reference_keep_ratio": ref_keep,
        "fg_recall_gain_pp_at_ref": round(
            (dyn_ref.foreground_recall - uni_ref.foreground_recall) * 100.0, 2
        ),
        "rel_l2_reduction_factor_at_ref": round(
            uni_ref.query_attn_rel_l2_err / max(dyn_ref.query_attn_rel_l2_err, 1e-8), 2
        ),
    }
    return meta, sweep_records, breakdown


def _time_progressive_prefill(
    stack: ProgressiveVLMPrefillStack,
    vision_tokens: torch.Tensor,
    text_prefix: torch.Tensor,
    text_suffix: torch.Tensor,
    schedule: ProgressiveScheduleConfig,
    slices: tuple[Any, ...] | None,
    initial_attention_scores: torch.Tensor | None,
    *,
    warmup_runs: int,
    timed_runs: int,
    device: torch.device,
) -> tuple[Any, float, float]:
    """Synchronized real wall-clock TTFT measurement for a progressive prefill schedule."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = stack(
                vision_tokens,
                text_prefix=text_prefix,
                text_suffix=text_suffix,
                schedule=schedule,
                slices=slices,
                initial_attention_scores=initial_attention_scores,
            )
            synchronize_device(device)

        latencies_ms: list[float] = []
        last_out = None
        for _ in range(timed_runs):
            synchronize_device(device)
            t0 = time.perf_counter()
            last_out = stack(
                vision_tokens,
                text_prefix=text_prefix,
                text_suffix=text_suffix,
                schedule=schedule,
                slices=slices,
                initial_attention_scores=initial_attention_scores,
            )
            synchronize_device(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    return last_out, float(np.median(arr)), float(np.percentile(arr, 95))


def _run_suite_b_progressive(
    cfg: dict[str, Any],
    workload: MultiSliceVisualWorkload,
    stack: ProgressiveVLMPrefillStack,
    text_prefix: torch.Tensor,
    text_suffix: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, Any], list[ProgressiveScheduleRecord], dict[str, Any]]:
    """Suite B: Real wall-clock TTFT, KV cache, FLOPs, recall & fidelity across schedules."""
    sb = cfg.get("suite_b", {})
    num_layers = int(sb.get("num_layers", 12))
    hidden_dim = int(sb.get("hidden_dim", 768))
    num_heads = int(sb.get("num_heads", 12))
    mlp_ratio = float(sb.get("mlp_ratio", 4.0))
    final_keep_ratios = [float(r) for r in sb.get("final_keep_ratios", [0.15, 0.25, 0.35, 0.50])]
    warmup_runs = int(sb.get("warmup_runs", 1))
    timed_runs = int(sb.get("timed_runs", 4))
    horizon_ratio = float(sb.get("horizon_ratio", 0.75))

    batch_size, orig_vis_n, _ = workload.tokens.shape
    num_prefix = int(text_prefix.shape[1])
    num_suffix = int(text_suffix.shape[1])
    num_text = num_prefix + num_suffix
    fg_mask_dev = workload.foreground_mask.to(device=device)
    total_fg = float(fg_mask_dev.sum().item())

    # Reference dense unpruned pass (realistic zero-oracle inference: no pre-computed attention map)
    dense_sched = build_progressive_schedule(num_layers, 1.0, preset="dense")
    dense_out, dense_med_ms, dense_p95_ms = _time_progressive_prefill(
        stack,
        workload.tokens,
        text_prefix,
        text_suffix,
        dense_sched,
        workload.slices,
        None,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        device=device,
    )
    dense_kv_mb = estimate_kv_cache_mb(
        batch_size=batch_size,
        num_tokens=orig_vis_n + num_text,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        bytes_per_element=2,
    )
    dense_suffix_ref = dense_out.text_suffix_states.float()
    dense_suffix_norm = torch.linalg.vector_norm(dense_suffix_ref, ord=2, dim=-1).clamp_min(1e-6)

    records: list[ProgressiveScheduleRecord] = [
        ProgressiveScheduleRecord(
            schedule_key="dense",
            display_name=SUITE_B_SCHEDULE_LABELS["dense"],
            final_keep_ratio=1.0,
            avg_visual_tokens_per_layer=float(orig_vis_n),
            final_visual_tokens=orig_vis_n,
            ttft_median_ms=dense_med_ms,
            ttft_p95_ms=dense_p95_ms,
            ttft_speedup=1.0,
            kv_cache_mb=dense_kv_mb,
            kv_reduction_pct=0.0,
            prefill_flops_ratio=1.0,
            flops_speedup=1.0,
            final_foreground_recall=1.0,
            text_suffix_cosine_sim=1.0,
            text_suffix_rel_l2_err=0.0,
            retained_token_mass_ratio=1.0,
        )
    ]

    # Cache selected outputs for Suite C co-design reuse
    cached_outputs: dict[str, Any] = {"dense_1.00": dense_out}

    # Compare 4 realistic schedules (zero oracle attention leakage; live layer T2V attention only):
    #   (key, preset, strategy_name, use_dynamic_slice_budget)
    schedule_defs: list[tuple[str, str, str, bool]] = [
        ("single_shot_attn", "single_shot_early", "attention_saliency", False),
        ("pyramid_drop_flat", "pyramid_drop", "div_merge", False),
        ("pyramid_drop_dynamic", "pyramid_drop", "div_merge", True),
        ("hybrid_dynamic_pyramid", "hybrid_dynamic_pyramid", "div_merge", True),
    ]

    for keep_r in final_keep_ratios:
        for sched_key, preset, strat_name, use_dyn in schedule_defs:
            sched = build_progressive_schedule(
                num_layers,
                keep_r,
                preset=preset,  # type: ignore[arg-type]
                num_stages=3,
                horizon_ratio=horizon_ratio,
                curve="geometric",
                strategy_name=strat_name,
                use_dynamic_slice_budget=use_dyn,
                use_proportional_attention=True,
                vision_bidirectional=True,
            )
            out, med_ms, p95_ms = _time_progressive_prefill(
                stack,
                workload.tokens,
                text_prefix,
                text_suffix,
                sched,
                workload.slices if use_dyn else None,
                None,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
                device=device,
            )

            avg_total_tok = out.avg_visual_tokens_per_layer + num_text
            kv_mb = estimate_kv_cache_mb(
                batch_size=batch_size,
                num_tokens=round(avg_total_tok),
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                bytes_per_element=2,
            )
            kv_red_pct = (1.0 - kv_mb / max(dense_kv_mb, 1e-12)) * 100.0
            flops_ratio = sched.estimate_prefill_flops_ratio(
                orig_vis_n, num_text, hidden_dim, mlp_ratio=mlp_ratio
            )

            kept_fg = float(fg_mask_dev[out.kept_original_indices].float().sum(dim=-1).mean())
            fg_rec = kept_fg / max(total_fg, 1.0)

            suf = out.text_suffix_states.float()
            suf_cos = float(F.cosine_similarity(dense_suffix_ref, suf, dim=-1).mean().item())
            suf_err = float(
                (
                    torch.linalg.vector_norm(dense_suffix_ref - suf, ord=2, dim=-1)
                    / dense_suffix_norm
                )
                .mean()
                .item()
            )
            retained_mass_ratio = float(out.token_weights.sum(dim=-1).mean().item()) / float(
                orig_vis_n
            )

            records.append(
                ProgressiveScheduleRecord(
                    schedule_key=sched_key,
                    display_name=SUITE_B_SCHEDULE_LABELS[sched_key],
                    final_keep_ratio=keep_r,
                    avg_visual_tokens_per_layer=out.avg_visual_tokens_per_layer,
                    final_visual_tokens=int(out.vision_states.shape[1]),
                    ttft_median_ms=med_ms,
                    ttft_p95_ms=p95_ms,
                    ttft_speedup=dense_med_ms / max(med_ms, 1e-6),
                    kv_cache_mb=kv_mb,
                    kv_reduction_pct=kv_red_pct,
                    prefill_flops_ratio=flops_ratio,
                    flops_speedup=1.0 / max(flops_ratio, 1e-8),
                    final_foreground_recall=fg_rec,
                    text_suffix_cosine_sim=suf_cos,
                    text_suffix_rel_l2_err=suf_err,
                    retained_token_mass_ratio=retained_mass_ratio,
                )
            )

            if sched_key == "hybrid_dynamic_pyramid":
                cached_outputs[f"{sched_key}_{keep_r:.2f}"] = (out, fg_rec)

    param_count_m = sum(p.numel() for p in stack.parameters()) / 1e6
    meta = {
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "mlp_ratio": mlp_ratio,
        "params_millions": round(param_count_m, 2),
        "orig_visual_tokens": orig_vis_n,
        "num_prefix_tokens": num_prefix,
        "num_suffix_tokens": num_suffix,
        "dense_seq_len": orig_vis_n + num_text,
        "dense_ttft_median_ms": round(dense_med_ms, 3),
        "dense_kv_cache_mb": round(dense_kv_mb, 3),
        "horizon_ratio": horizon_ratio,
    }
    return meta, records, cached_outputs


def _run_suite_c_codesign_kv(
    cfg: dict[str, Any],
    workload: MultiSliceVisualWorkload,
    stack: ProgressiveVLMPrefillStack,
    cached_outputs: dict[str, Any],
    *,
    num_prefix: int,
    num_suffix: int,
) -> tuple[dict[str, Any], list[CoDesignKVRecord]]:
    """Suite C: Joint Cross-Layer Progressive Pruning x Sink-KIVI 4-bit/2-bit KV Co-Design."""
    from antares_lab.generative.kv_quant.attention import (
        QuantizedKVCache,
        decode_attention_with_kv_cache,
    )
    from antares_lab.generative.kv_quant.quantizer import build_kv_quantizer

    sc = cfg.get("suite_c", {})
    num_layers = stack.num_layers
    hidden_dim = stack.hidden_dim
    num_heads = stack.num_heads
    head_dim = hidden_dim // num_heads
    group_size = int(sc.get("group_size", 32))
    num_sink_tokens = int(sc.get("num_sink_tokens", 4))
    recent_window = int(sc.get("recent_window", 32))
    target_keeps = [float(r) for r in sc.get("keep_ratios", [0.35, 0.25])]

    # Use last decoder block's QKV projection on the dense vs. progressive hidden states
    # to construct authentic multi-head K/V states and suffix decode queries.
    last_block = stack.layers[-1]
    dense_out = cached_outputs["dense_1.00"]

    def _project_qkv(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            b, s, _ = hidden.shape
            qkv = last_block.qkv(last_block.norm1(hidden)).reshape(b, s, 3, num_heads, head_dim)
            q, k, v = qkv.unbind(dim=2)
            return (
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
            )

    q_dense_all, k_dense, v_dense = _project_qkv(dense_out.hidden_states)
    q_decode = q_dense_all[:, :, -num_suffix:, :].contiguous()  # (B, H, T_suf, Dh)
    dense_seq_len = int(k_dense.shape[2])

    # Unquantized dense FP16 oracle decode attention output
    with torch.no_grad():
        oracle_attn = F.scaled_dot_product_attention(
            q_decode.float(), k_dense.float(), v_dense.float()
        )

    dense_fp16_cache = QuantizedKVCache(build_kv_quantizer("fp16_baseline"))
    dense_fp16_cache.prefill(k_dense, v_dense)
    dense_total_kv_mb = (dense_fp16_cache.memory_bytes() * num_layers) / (1024.0 * 1024.0)

    def _eval_point(
        *,
        label: str,
        short_label: str,
        schedule_key: str,
        final_keep: float,
        quant_method: str,
        quant_bits: int,
        hidden: torch.Tensor,
        avg_tokens_per_layer: float,
        fg_recall: float,
        token_weights: torch.Tensor | None,
    ) -> CoDesignKVRecord:
        _, k_cur, v_cur = _project_qkv(hidden)
        quantizer = build_kv_quantizer(
            quant_method,
            group_size=group_size,
            num_sink_tokens=num_sink_tokens,
            recent_window=recent_window,
        )
        cache = QuantizedKVCache(quantizer)
        cache.prefill(k_cur, v_cur)

        # Effective bit width from actual packed QuantizedKVCache bytes, scaled to exact
        # progressive layer-averaged token count across all L decoder layers.
        eff_bits = cache.effective_bits_per_elem()
        batch_size = int(k_cur.shape[0])
        total_kv_bytes = (
            2.0 * batch_size * num_layers * avg_tokens_per_layer * hidden_dim * (eff_bits / 8.0)
        )
        total_kv_mb = total_kv_bytes / (1024.0 * 1024.0)
        comp_ratio = dense_total_kv_mb / max(total_kv_mb, 1e-12)
        red_pct = (1.0 - total_kv_mb / max(dense_total_kv_mb, 1e-12)) * 100.0

        # Evaluate real decode attention fidelity (applying proportional log(m_j) bias on
        # visual columns when progressive merging was used).
        with torch.no_grad():
            full_w: torch.Tensor | None = None
            if token_weights is not None:
                b_sz, _, s_cur, _ = k_cur.shape
                full_w = torch.ones((b_sz, s_cur), device=k_cur.device, dtype=torch.float32)
                vis_len = int(token_weights.shape[1])
                full_w[:, num_prefix : num_prefix + vis_len] = token_weights.to(
                    device=k_cur.device, dtype=torch.float32
                )
            cand_out, _ = decode_attention_with_kv_cache(q_decode, cache, token_weights=full_w)

        # Compute fidelity against the dense FP16 unpruned oracle
        cand_f = cand_out.float()
        ora_f = oracle_attn.float()
        cos_val = float(F.cosine_similarity(ora_f, cand_f, dim=-1).mean().item())
        diff = torch.linalg.vector_norm(ora_f - cand_f, ord=2, dim=-1)
        ref = torch.linalg.vector_norm(ora_f, ord=2, dim=-1).clamp_min(1e-6)
        l2_val = float((diff / ref).mean().item())

        return CoDesignKVRecord(
            label=label,
            short_label=short_label,
            schedule_key=schedule_key,
            final_keep_ratio=final_keep,
            quant_method=quant_method,
            quant_bits=quant_bits,
            avg_total_tokens_per_layer=avg_tokens_per_layer,
            effective_bits=eff_bits,
            total_kv_mb=total_kv_mb,
            kv_reduction_pct=red_pct,
            total_kv_compression_ratio=comp_ratio,
            decode_attn_cosine_sim=cos_val,
            decode_attn_rel_l2_err=l2_val,
            final_foreground_recall=fg_recall,
        )

    records: list[CoDesignKVRecord] = [
        _eval_point(
            label="Dense (100%) + FP16",
            short_label="Dense\nFP16",
            schedule_key="dense",
            final_keep=1.0,
            quant_method="fp16_baseline",
            quant_bits=16,
            hidden=dense_out.hidden_states,
            avg_tokens_per_layer=float(dense_seq_len),
            fg_recall=1.0,
            token_weights=None,
        ),
        _eval_point(
            label="Dense (100%) + Sink-KIVI 4b",
            short_label="Dense\n4-bit",
            schedule_key="dense",
            final_keep=1.0,
            quant_method="sink_kivi_int4",
            quant_bits=4,
            hidden=dense_out.hidden_states,
            avg_tokens_per_layer=float(dense_seq_len),
            fg_recall=1.0,
            token_weights=None,
        ),
    ]

    for kr in target_keeps:
        key = f"hybrid_dynamic_pyramid_{kr:.2f}"
        if key not in cached_outputs:
            continue
        p_out, fg_rec = cached_outputs[key]
        avg_tot = p_out.avg_visual_tokens_per_layer + num_prefix + num_suffix
        pct = round(kr * 100)
        records.append(
            _eval_point(
                label=f"Hybrid Prog ({pct}%) + FP16",
                short_label=f"Hybrid {pct}%\nFP16",
                schedule_key="hybrid_dynamic_pyramid",
                final_keep=kr,
                quant_method="fp16_baseline",
                quant_bits=16,
                hidden=p_out.hidden_states,
                avg_tokens_per_layer=avg_tot,
                fg_recall=fg_rec,
                token_weights=p_out.token_weights,
            )
        )
        records.append(
            _eval_point(
                label=f"Hybrid Prog ({pct}%) + Sink-KIVI 4b",
                short_label=f"Hybrid {pct}%\n+4-bit",
                schedule_key="hybrid_dynamic_pyramid",
                final_keep=kr,
                quant_method="sink_kivi_int4",
                quant_bits=4,
                hidden=p_out.hidden_states,
                avg_tokens_per_layer=avg_tot,
                fg_recall=fg_rec,
                token_weights=p_out.token_weights,
            )
        )
        records.append(
            _eval_point(
                label=f"Hybrid Prog ({pct}%) + Sink-KIVI 2b",
                short_label=f"Hybrid {pct}%\n+2-bit",
                schedule_key="hybrid_dynamic_pyramid",
                final_keep=kr,
                quant_method="sink_kivi_int2",
                quant_bits=2,
                hidden=p_out.hidden_states,
                avg_tokens_per_layer=avg_tot,
                fg_recall=fg_rec,
                token_weights=p_out.token_weights,
            )
        )

    best_4b = max(
        (r for r in records if r.quant_bits == 4 and r.schedule_key != "dense"),
        key=lambda r: r.total_kv_compression_ratio,
        default=records[-1],
    )
    best_2b = max(
        (r for r in records if r.quant_bits == 2 and r.schedule_key != "dense"),
        key=lambda r: r.total_kv_compression_ratio,
        default=records[-1],
    )
    meta = {
        "group_size": group_size,
        "num_sink_tokens": num_sink_tokens,
        "recent_window": recent_window,
        "dense_fp16_kv_mb": round(dense_total_kv_mb, 3),
        "best_4bit_compression": round(best_4b.total_kv_compression_ratio, 2),
        "best_4bit_attn_cos": round(best_4b.decode_attn_cosine_sim, 5),
        "best_2bit_compression": round(best_2b.total_kv_compression_ratio, 2),
        "best_2bit_attn_cos": round(best_2b.decode_attn_cosine_sim, 5),
    }
    return meta, records


def render_dynamic_progressive_chart(
    report: DynamicProgressiveBenchmarkReport,
    out_path: Path,
) -> None:
    """Render 300-DPI four-panel publication chart (zero overlap, hardware-neutral)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )

    c_indigo = "#4F46E5"
    c_teal = "#0D9488"
    c_amber = "#D97706"
    c_rose = "#E11D48"
    c_slate = "#64748B"

    fig = plt.figure(figsize=(15.6, 10.9), dpi=300, facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.062,
        right=0.935,
        top=0.875,
        bottom=0.075,
        wspace=0.24,
        hspace=0.33,
    )

    # ---- Panel A: Multi-Image Dynamic vs. Uniform Foreground Recall ----
    ax_a = fig.add_subplot(gs[0, 0])
    ref_r = report.suite_a_meta["reference_keep_ratio"]
    l2_at_ref = {
        r.method: r.query_attn_rel_l2_err
        for r in report.suite_a_sweep
        if abs(r.keep_ratio - ref_r) < 1e-6
    }
    style_a = {
        "dynamic_divmerge": (c_indigo, "o", "-", 2.8),
        "dynamic_attention": (c_teal, "s", "--", 1.8),
        "uniform_divmerge": (c_amber, "^", "-", 2.4),
        "uniform_attention": (c_rose, "D", ":", 1.8),
        "uniform_stride": (c_slate, "v", "-.", 1.8),
    }
    for key, (col, mk, ls, lw) in style_a.items():
        pts = [r for r in report.suite_a_sweep if r.method == key]
        if not pts:
            continue
        xs = [r.keep_ratio * 100.0 for r in pts]
        ys = [r.foreground_recall * 100.0 for r in pts]
        l2_tag = f" (L2={l2_at_ref[key]:.3f})" if key in l2_at_ref else ""
        ax_a.plot(
            xs,
            ys,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=6.2,
            label=f"{SUITE_A_METHOD_LABELS[key]}{l2_tag}",
        )

    # Highlight dynamic vs uniform gap at reference_keep_ratio
    dyn_pt = next(
        (
            r
            for r in report.suite_a_sweep
            if r.method == "dynamic_divmerge" and abs(r.keep_ratio - ref_r) < 1e-6
        ),
        None,
    )
    uni_pt = next(
        (
            r
            for r in report.suite_a_sweep
            if r.method == "uniform_divmerge" and abs(r.keep_ratio - ref_r) < 1e-6
        ),
        None,
    )
    dyn_attn_pt = next(
        (
            r
            for r in report.suite_a_sweep
            if r.method == "dynamic_attention" and abs(r.keep_ratio - ref_r) < 1e-6
        ),
        None,
    )
    if dyn_pt and uni_pt:
        x_ref = ref_r * 100.0
        y_hi = dyn_pt.foreground_recall * 100.0
        y_lo = uni_pt.foreground_recall * 100.0
        ax_a.annotate(
            "",
            xy=(x_ref, y_hi - 1.5),
            xytext=(x_ref, y_lo + 1.5),
            arrowprops={"arrowstyle": "<->", "color": c_indigo, "lw": 1.35},
        )
        dm_vs_attn = (
            dyn_attn_pt.query_attn_rel_l2_err / max(dyn_pt.query_attn_rel_l2_err, 1e-8)
            if dyn_attn_pt
            else 1.0
        )
        ax_a.text(
            x_ref + 1.8,
            0.5 * (y_hi + y_lo) + 8.5,
            f"+{y_hi - y_lo:.1f} pp FG Recall\nDivMerge: {dm_vs_attn:.1f}x Lower L2 vs Attn",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=c_indigo,
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#EEF2FF",
                "edgecolor": "#C7D2FE",
                "linewidth": 0.85,
            },
        )

    ax_a.set_ylim(8, 108)
    ax_a.set_xlim(11, 74)
    ax_a.set_title(
        f"A. Multi-Image Budget Allocation ({report.suite_a_meta['total_original_tokens']} Visual Tokens, 4 Slices)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax_a.set_xlabel("Global Visual Token Keep Ratio (%)", fontsize=9.8, color="#1E293B")
    ax_a.set_ylabel("Foreground Patch Recall (%)", fontsize=9.8, color="#1E293B")
    ax_a.grid(True, alpha=0.8)
    ax_a.legend(fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94, loc="lower right")

    # ---- Panel B: Per-Slice Entropy Reallocation at Reference Budget ----
    ax_b = fig.add_subplot(gs[0, 1])
    b_rows = report.suite_a_breakdown
    x_pos = np.arange(len(b_rows))
    bar_w = 0.34
    uni_pcts = [r.uniform_keep_ratio * 100.0 for r in b_rows]
    dyn_pcts = [r.dynamic_keep_ratio * 100.0 for r in b_rows]

    bars_u = ax_b.bar(
        x_pos - bar_w / 2,
        uni_pcts,
        bar_w,
        color="#94A3B8",
        edgecolor="white",
        label=f"Uniform Budget ({ref_r * 100:.0f}% Each)",
    )
    bars_d = ax_b.bar(
        x_pos + bar_w / 2,
        dyn_pcts,
        bar_w,
        color=c_indigo,
        edgecolor="white",
        label="Entropy Dynamic Allocator",
    )

    for b_u, b_d, row in zip(bars_u, bars_d, b_rows, strict=True):
        ax_b.text(
            b_u.get_x() + b_u.get_width() / 2.0,
            b_u.get_height() + 1.8,
            f"{row.uniform_keep_ratio * 100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#475569",
        )
        ax_b.text(
            b_d.get_x() + b_d.get_width() / 2.0,
            b_d.get_height() + 1.8,
            f"{row.dynamic_keep_ratio * 100:.0f}%\n(C={row.complexity_score:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=c_indigo,
        )

    ax_b.axhline(ref_r * 100.0, color=c_slate, linestyle=":", linewidth=1.0)
    ax_b.set_ylim(0, 118)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(
        [SLICE_ROLE_LABELS.get(r.slice_role, r.slice_id) for r in b_rows],
        fontsize=8.8,
        color="#1E293B",
    )
    ax_b.set_title(
        f"B. Per-Slice Token Reallocation at {ref_r * 100:.0f}% Global Budget (Exact Water-Filling)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax_b.set_ylabel("Per-Slice Retained Token Ratio (%)", fontsize=9.8, color="#1E293B")
    ax_b.grid(True, axis="y", alpha=0.8)
    ax_b.legend(fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92, loc="upper center")

    # ---- Panel C: Cross-Layer Progressive Prefill TTFT Speedup vs. FG Recall ----
    ax_c = fig.add_subplot(gs[1, 0])
    style_c = {
        "hybrid_dynamic_pyramid": (c_indigo, "o", "-", 2.6),
        "pyramid_drop_dynamic": (c_teal, "s", "--", 2.2),
        "pyramid_drop_flat": (c_amber, "^", "-.", 2.0),
        "single_shot_attn": (c_rose, "D", ":", 2.0),
    }

    max_sp = 1.0
    min_sp = 1.0
    for key, (col, mk, ls, lw) in style_c.items():
        pts = sorted(
            [r for r in report.suite_b_progressive if r.schedule_key == key],
            key=lambda r: r.ttft_speedup,
        )
        if not pts:
            continue
        xs = [r.ttft_speedup for r in pts]
        ys = [r.final_foreground_recall * 100.0 for r in pts]
        max_sp = max(max_sp, max(xs))
        min_sp = min(min_sp, min(xs))
        ax_c.plot(
            xs,
            ys,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=6.6,
            label=SUITE_B_SCHEDULE_LABELS[key],
        )

    # Annotate Hybrid Dynamic + Pyramid operating points cleanly inside open right area
    hyb_25 = next(
        (
            r
            for r in report.suite_b_progressive
            if r.schedule_key == "hybrid_dynamic_pyramid" and abs(r.final_keep_ratio - 0.25) < 1e-6
        ),
        None,
    )
    if hyb_25:
        ax_c.annotate(
            f"Hybrid 25% Final\n{hyb_25.ttft_speedup:.2f}x TTFT | -{hyb_25.kv_reduction_pct:.0f}% KV\n"
            f"FG {hyb_25.final_foreground_recall * 100:.1f}% | Cos {hyb_25.text_suffix_cosine_sim:.4f}",
            xy=(hyb_25.ttft_speedup, hyb_25.final_foreground_recall * 100.0),
            xytext=(42, 4),
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold",
            color=c_indigo,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#EEF2FF",
                "edgecolor": "#A5B4FC",
                "linewidth": 0.85,
            },
            arrowprops={"arrowstyle": "->", "color": c_indigo, "lw": 1.1},
        )

    hyb_15 = next(
        (
            r
            for r in report.suite_b_progressive
            if r.schedule_key == "hybrid_dynamic_pyramid" and abs(r.final_keep_ratio - 0.15) < 1e-6
        ),
        None,
    )
    if hyb_15:
        ax_c.annotate(
            f"Hybrid 15% ({hyb_15.ttft_speedup:.2f}x, -{hyb_15.kv_reduction_pct:.0f}% KV)",
            xy=(hyb_15.ttft_speedup, hyb_15.final_foreground_recall * 100.0),
            xytext=(10, -2),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color=c_indigo,
        )

    # Dense reference marker at (1.0, 100%)
    ax_c.scatter([1.0], [100.0], color=c_slate, s=75, marker="*", zorder=5, label="Dense (1.00x)")
    ax_c.set_xlim(min(0.75, min_sp - 0.08), max_sp + 0.25)
    ax_c.set_ylim(-6, 108)
    sb_meta = report.suite_b_meta
    ax_c.set_title(
        f"C. Cross-Layer Progressive Prefill ({sb_meta['num_layers']}L D={sb_meta['hidden_dim']}, S={sb_meta['dense_seq_len']})",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax_c.set_xlabel(
        "Measured Wall-Clock TTFT Speedup vs. Dense (Higher=Faster)", fontsize=9.6, color="#1E293B"
    )
    ax_c.set_ylabel("End-to-End Foreground Recall (%)", fontsize=9.8, color="#1E293B")
    ax_c.grid(True, alpha=0.8)
    ax_c.legend(fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94, loc="upper right")

    # ---- Panel D: Joint Progressive Pruning x Sink-KIVI KV Compression ----
    ax_d = fig.add_subplot(gs[1, 1])
    c_rows = report.suite_c_codesign
    x_c = np.arange(len(c_rows))
    bar_colors = []
    for r in c_rows:
        if r.schedule_key == "dense" and r.quant_bits == 16:
            bar_colors.append("#94A3B8")
        elif r.schedule_key == "dense":
            bar_colors.append(c_amber)
        elif r.quant_bits == 16:
            bar_colors.append(c_teal)
        elif r.quant_bits == 4:
            bar_colors.append(c_indigo)
        else:
            bar_colors.append(c_rose)

    kv_vals = [r.total_kv_mb for r in c_rows]
    bars_kv = ax_d.bar(x_c, kv_vals, width=0.58, color=bar_colors, edgecolor="white", linewidth=0.8)

    max_kv = max(kv_vals) if kv_vals else 1.0
    for bar, r in zip(bars_kv, c_rows, strict=True):
        h = bar.get_height()
        lbl = f"{h:.1f} MiB\n({r.total_kv_compression_ratio:.1f}x)"
        ax_d.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.02 * max_kv,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#1E293B",
        )

    # Secondary axis positioned cleanly ABOVE the tallest bar label (zero overlap)
    ax_d2 = ax_d.twinx()
    cos_vals = [r.decode_attn_cosine_sim for r in c_rows]
    ax_d2.plot(
        x_c,
        cos_vals,
        color="#0F172A",
        marker="o",
        linewidth=1.9,
        markersize=5.4,
        linestyle="-",
        label="Decode Attn Cosine (Right Axis)",
        zorder=5,
    )
    min_cos = min(cos_vals) if cos_vals else 0.9
    ax_d2.set_ylim(min(0.82, min_cos - 0.14), 1.045)
    ax_d2.set_ylabel("Decode Attention Cosine vs. Dense FP16", fontsize=9.1, color="#0F172A")
    ax_d2.spines["right"].set_color("#94A3B8")
    ax_d2.legend(fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94, loc="upper right")

    ax_d.set_ylim(0, max_kv * 1.54)
    ax_d.set_xticks(x_c)
    ax_d.set_xticklabels([r.short_label for r in c_rows], fontsize=7.5, color="#1E293B")
    ax_d.set_ylabel(
        "Total Multi-Layer KV Footprint (MiB, Lower=Better)", fontsize=9.3, color="#1E293B"
    )
    ax_d.set_title(
        "D. Multiplicative Co-Design: Progressive Pruning × Sink-KIVI KV Quant",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax_d.grid(True, axis="y", alpha=0.8)

    # Compact summary box placed cleanly in the open mid-right space (below Cos line, above bars)
    sc_m = report.suite_c_meta
    summary_d = (
        f"Best 4-bit Co-Design: {sc_m['best_4bit_compression']:.1f}x KV Comp. "
        f"(Cos {sc_m['best_4bit_attn_cos']:.4f})\n"
        f"Best 2-bit Co-Design: {sc_m['best_2bit_compression']:.1f}x KV Comp. "
        f"(Cos {sc_m['best_2bit_attn_cos']:.4f})"
    )
    ax_d.text(
        0.98,
        0.56,
        summary_d,
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        family="monospace",
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "#F8FAFC",
            "edgecolor": "#94A3B8",
            "linewidth": 0.8,
        },
    )

    hw = report.hardware
    fig.suptitle(
        "Antares Lab · Dynamic Multi-Slice Budgeting & Cross-Layer Progressive VLM Pruning Frontier",
        fontsize=13.4,
        fontweight="bold",
        color="#0F172A",
        y=0.964,
    )
    fig.text(
        0.5,
        0.927,
        f"PyTorch {hw['torch_version']} ({hw['device'].upper()} · {hw['dtype']}) | "
        f"{sb_meta['num_layers']}L D={sb_meta['hidden_dim']} ({sb_meta['params_millions']:.1f}M) | "
        f"4 Heterogeneous Visual Slices ({sb_meta['orig_visual_tokens']} Tokens) × Cumulative DivMerge × Sink-KIVI",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def run_dynamic_progressive_benchmark(
    cfg: dict[str, Any],
    *,
    device_override: str | None = None,
    generate_plots: bool = True,
    base_dir: Path | None = None,
) -> DynamicProgressiveBenchmarkReport:
    """Execute the complete Sprint 4 Dynamic Multi-Slice & Progressive Pruning benchmark."""
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)

    hw_cfg = cfg.get("hardware", {})
    req_dev = device_override or str(hw_cfg.get("device", "auto"))
    device = resolve_device(req_dev)
    dtype = _resolve_dtype(str(hw_cfg.get("dtype", "float32")), device)
    dev_info = collect_device_info(device).to_dict()
    dev_info["dtype"] = str(dtype).replace("torch.", "")

    sb = cfg.get("suite_b", {})
    hidden_dim = int(sb.get("hidden_dim", 768))
    num_layers = int(sb.get("num_layers", 12))
    num_heads = int(sb.get("num_heads", 12))
    mlp_ratio = float(sb.get("mlp_ratio", 4.0))
    num_prefix = int(sb.get("num_prefix_tokens", 16))
    num_suffix = int(sb.get("num_suffix_tokens", 32))

    wl_cfg = cfg.get("workload", {})
    dense_grid = tuple(int(x) for x in wl_cfg.get("dense_grid", [24, 24]))
    sparse_grid = tuple(int(x) for x in wl_cfg.get("sparse_grid", [24, 24]))
    compact_grid = tuple(int(x) for x in wl_cfg.get("compact_grid", [16, 16]))
    num_probe_queries = int(wl_cfg.get("num_probe_queries", 32))

    timings: dict[str, float] = {}

    t_plan = time.perf_counter()
    tiling_summary = _run_tiling_plan_check(cfg)
    workload = generate_multi_image_workload(
        batch_size=1,
        hidden_dim=hidden_dim,
        dense_grid=(dense_grid[0], dense_grid[1]),
        sparse_grid=(sparse_grid[0], sparse_grid[1]),
        compact_grid=(compact_grid[0], compact_grid[1]),
        num_probe_queries=num_probe_queries,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    timings["workload_setup"] = time.perf_counter() - t_plan

    t_a = time.perf_counter()
    sa_meta, sa_sweep, sa_breakdown = _run_suite_a_dynamic_budget(cfg, workload, device)
    timings["suite_a_dynamic_budget"] = time.perf_counter() - t_a

    t_b = time.perf_counter()
    stack = _init_realistic_vlm_stack(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    text_prefix, text_suffix = _build_text_context(
        workload,
        num_prefix=num_prefix,
        num_suffix=num_suffix,
        seed=seed,
    )
    sb_meta, sb_records, cached_outputs = _run_suite_b_progressive(
        cfg, workload, stack, text_prefix, text_suffix, device
    )
    timings["suite_b_progressive"] = time.perf_counter() - t_b

    t_c = time.perf_counter()
    sc_meta, sc_records = _run_suite_c_codesign_kv(
        cfg,
        workload,
        stack,
        cached_outputs,
        num_prefix=num_prefix,
        num_suffix=num_suffix,
    )
    timings["suite_c_codesign_kv"] = time.perf_counter() - t_c
    timings["total_sec"] = sum(timings.values())

    report = DynamicProgressiveBenchmarkReport(
        suite_name=str(cfg.get("suite_name", "dynamic_progressive_local")),
        hardware=dev_info,
        config=cfg,
        timings_sec=timings,
        tiling_plan_summary=tiling_summary,
        suite_a_meta=sa_meta,
        suite_a_sweep=sa_sweep,
        suite_a_breakdown=sa_breakdown,
        suite_b_meta=sb_meta,
        suite_b_progressive=sb_records,
        suite_c_meta=sc_meta,
        suite_c_codesign=sc_records,
    )

    root = Path.cwd() if base_dir is None else base_dir
    out_cfg = cfg.get("outputs", {})
    if "json_path" in out_cfg:
        jpath = root / str(out_cfg["json_path"])
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    if generate_plots and "chart_path" in out_cfg:
        cpath = root / str(out_cfg["chart_path"])
        render_dynamic_progressive_chart(report, cpath)

    return report
