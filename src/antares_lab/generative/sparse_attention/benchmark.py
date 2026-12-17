"""Native Sparse Attention (NSA) scaling, NIAH retrieval & Sink-KIVI co-design benchmark suite."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import yaml

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from antares_lab.core import (
    collect_device_info,
    profile_callable,
    resolve_device,
    seed_everything,
)
from antares_lab.generative.kv_quant import QuantizedKVCache, build_kv_quantizer
from antares_lab.generative.sparse_attention.config import NSAConfig
from antares_lab.generative.sparse_attention.module import NSACoreAttention
from antares_lab.generative.sparse_attention.ops import (
    _select_blocks_from_group_scores,
    block_topk_attention,
    compute_nsa_sparsity_stats,
    dense_causal_sdpa,
    sliding_window_attention,
)

SUITE_A_DEFAULT_METHODS: list[str] = [
    "dense_sdpa",
    "sliding_window",
    "block_topk",
    "nsa_3branch",
]

SUITE_C_DEFAULT_METHODS: list[str] = [
    "dense_fp16",
    "nsa_fp16",
    "nsa_naive_int4",
    "nsa_sink_kivi_int4",
    "nsa_naive_int2",
    "nsa_sink_kivi_int2",
]

METHOD_DISPLAY: dict[str, str] = {
    "dense_sdpa": "Dense SDPA",
    "sliding_window": "Sliding Window",
    "block_topk": "Block Top-K",
    "nsa_3branch": "NSA 3-Branch (Ours)",
}

CODESIGN_DISPLAY: dict[str, tuple[str, str, str, str]] = {
    # key: (label, short_label, attention_kind, quant_method)
    "dense_fp16": ("Dense SDPA · FP16", "Dense SDPA\nFP16", "dense", "fp16_baseline"),
    "nsa_fp16": ("NSA 3-Branch · FP16", "NSA 3-Branch\nFP16", "nsa", "fp16_baseline"),
    "nsa_naive_int4": (
        "NSA × Naive Per-Token 4-bit",
        "NSA × Naive\n4-bit",
        "nsa",
        "naive_token_int4",
    ),
    "nsa_sink_kivi_int4": (
        "NSA × Sink-KIVI 4-bit (Ours)",
        "NSA × Sink-KIVI\n4-bit",
        "nsa",
        "sink_kivi_int4",
    ),
    "nsa_naive_int2": (
        "NSA × Naive Per-Token 2-bit",
        "NSA × Naive\n2-bit",
        "nsa",
        "naive_token_int2",
    ),
    "nsa_sink_kivi_int2": (
        "NSA × Sink-KIVI 2-bit (Ours)",
        "NSA × Sink-KIVI\n2-bit",
        "nsa",
        "sink_kivi_int2",
    ),
}


@dataclass(frozen=True)
class NIAHWorkload:
    """Structured long-context Needle-in-a-Haystack GQA decode workload.

    Combines four realistic long-context serving phenomena:
      1. Attention sink prefix tokens (``[:num_sink_tokens]``).
      2. Temporally correlated haystack background with partial-match distractors.
      3. Distant multi-token passkey needle spans alternating block-interior and
         selection-block boundary-straddling placements across requested depths.
      4. Local recent window + persistent K-channel outliers (StreamingLLM / KIVI signature).
    """

    q: torch.Tensor  # (B, H_q, 1, D_head)
    k: torch.Tensor  # (B, H_kv, S, D_head)
    v: torch.Tensor  # (B, H_kv, S, D_head)
    depths: tuple[float, ...]
    needle_positions: tuple[int, ...]
    is_boundary_straddle: tuple[bool, ...]
    needle_len: int
    num_sink_tokens: int
    recent_window: int
    outlier_channel_indices: tuple[int, ...]


@dataclass(frozen=True)
class SparseAttnScalingRecord:
    """One measured (seq_len, method) operating point in Suite A."""

    seq_len: int
    method: str
    display_name: str
    decode_median_ms: float
    decode_p95_ms: float
    decode_speedup: float
    active_kv_tokens_decode: int
    decode_kv_reduction: float
    prefill_kv_reduction: float
    attn_cosine_sim: float
    attn_rel_l2_err: float
    needle_recall_pct: float
    peak_memory_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "method": self.method,
            "display_name": self.display_name,
            "decode_median_ms": round(self.decode_median_ms, 4),
            "decode_p95_ms": round(self.decode_p95_ms, 4),
            "decode_speedup": round(self.decode_speedup, 3),
            "active_kv_tokens_decode": self.active_kv_tokens_decode,
            "decode_kv_reduction": round(self.decode_kv_reduction, 3),
            "prefill_kv_reduction": round(self.prefill_kv_reduction, 3),
            "attn_cosine_sim": round(self.attn_cosine_sim, 5),
            "attn_rel_l2_err": round(self.attn_rel_l2_err, 5),
            "needle_recall_pct": round(self.needle_recall_pct, 2),
            "peak_memory_mb": (
                round(self.peak_memory_mb, 3) if self.peak_memory_mb is not None else None
            ),
        }


@dataclass(frozen=True)
class NIAHDepthRecord:
    """One measured (depth, method) point in Suite B (Needle-in-a-Haystack profile)."""

    depth_pct: int
    placement: str  # "interior" or "boundary"
    method: str
    display_name: str
    attn_cosine_sim: float
    attn_rel_l2_err: float
    needle_recall_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth_pct": self.depth_pct,
            "placement": self.placement,
            "method": self.method,
            "display_name": self.display_name,
            "attn_cosine_sim": round(self.attn_cosine_sim, 5),
            "attn_rel_l2_err": round(self.attn_rel_l2_err, 5),
            "needle_recall_pct": round(self.needle_recall_pct, 2),
        }


@dataclass(frozen=True)
class NSAKVCoDesignRecord:
    """One measured operating point in Suite C (Joint NSA 3-Branch x Sink-KIVI Co-Design)."""

    method: str
    label: str
    short_label: str
    attention_kind: str
    quant_method: str
    quant_bits: int
    effective_bits: float
    kv_mb: float
    kv_reduction_pct: float
    storage_compression_ratio: float
    active_kv_sparsity_ratio: float
    effective_decode_bw_reduction: float
    attn_cosine_sim: float
    attn_rel_l2_err: float
    needle_recall_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "label": self.label,
            "short_label": self.short_label,
            "attention_kind": self.attention_kind,
            "quant_method": self.quant_method,
            "quant_bits": self.quant_bits,
            "effective_bits": round(self.effective_bits, 3),
            "kv_mb": round(self.kv_mb, 4),
            "kv_reduction_pct": round(self.kv_reduction_pct, 2),
            "storage_compression_ratio": round(self.storage_compression_ratio, 3),
            "active_kv_sparsity_ratio": round(self.active_kv_sparsity_ratio, 3),
            "effective_decode_bw_reduction": round(self.effective_decode_bw_reduction, 3),
            "attn_cosine_sim": round(self.attn_cosine_sim, 5),
            "attn_rel_l2_err": round(self.attn_rel_l2_err, 5),
            "needle_recall_pct": round(self.needle_recall_pct, 2),
        }


@dataclass
class SparseAttnBenchmarkReport:
    """Complete reproducible NSA scaling, NIAH retrieval, and Sink-KIVI co-design report."""

    suite_name: str
    hardware: dict[str, Any]
    config: dict[str, Any]
    suite_a_meta: dict[str, Any]
    suite_a_records: list[SparseAttnScalingRecord] = field(default_factory=list)
    suite_b_meta: dict[str, Any] = field(default_factory=dict)
    suite_b_records: list[NIAHDepthRecord] = field(default_factory=list)
    suite_c_meta: dict[str, Any] = field(default_factory=dict)
    suite_c_records: list[NSAKVCoDesignRecord] = field(default_factory=list)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "timestamp_utc": self.timestamp_utc,
            "hardware": self.hardware,
            "config": self.config,
            "suite_a": {
                "meta": self.suite_a_meta,
                "records": [r.to_dict() for r in self.suite_a_records],
            },
            "suite_b": {
                "meta": self.suite_b_meta,
                "records": [r.to_dict() for r in self.suite_b_records],
            },
            "suite_c": {
                "meta": self.suite_c_meta,
                "records": [r.to_dict() for r in self.suite_c_records],
            },
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    def to_markdown_suite_a(self) -> str:
        header = [
            "| Context S | Method | Decode Median / P95 (ms) | Speedup | Active Decode KV | Decode KV Red. | Prefill KV Red. | Attn Cos ↑ | Rel L2 ↓ | Needle Recall ↑ |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [
            f"| {r.seq_len} | `{r.method}` | {r.decode_median_ms:.3f} / {r.decode_p95_ms:.3f} | "
            f"**{r.decode_speedup:.2f}×** | {r.active_kv_tokens_decode} | "
            f"{r.decode_kv_reduction:.2f}× | {r.prefill_kv_reduction:.2f}× | "
            f"{r.attn_cosine_sim:.4f} | {r.attn_rel_l2_err:.4f} | {r.needle_recall_pct:.1f}% |"
            for r in self.suite_a_records
        ]
        return "\n".join(header + rows)

    def to_markdown_suite_b(self) -> str:
        header = [
            "| Depth | Placement | Method | Attn Cos ↑ | Rel L2 ↓ | Needle Recall ↑ |",
            "| :---: | :---: | :--- | :---: | :---: | :---: |",
        ]
        rows = [
            f"| {r.depth_pct}% | {r.placement} | `{r.method}` | "
            f"{r.attn_cosine_sim:.4f} | {r.attn_rel_l2_err:.4f} | {r.needle_recall_pct:.1f}% |"
            for r in self.suite_b_records
        ]
        return "\n".join(header + rows)

    def to_markdown_suite_c(self) -> str:
        header = [
            "| Co-Design Configuration | Eff. Bits | 16L KV (MiB) | Storage Comp. | Active KV Sparsity | Eff. Decode BW Red. | Attn Cos ↑ | Rel L2 ↓ | Needle Recall ↑ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [
            f"| {r.label} | {r.effective_bits:.2f} | {r.kv_mb:.2f} (-{r.kv_reduction_pct:.1f}%) | "
            f"{r.storage_compression_ratio:.2f}× | {r.active_kv_sparsity_ratio:.2f}× | "
            f"**{r.effective_decode_bw_reduction:.2f}×** | {r.attn_cosine_sim:.4f} | "
            f"{r.attn_rel_l2_err:.4f} | {r.needle_recall_pct:.1f}% |"
            for r in self.suite_c_records
        ]
        return "\n".join(header + rows)


def load_sparse_attn_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file for sparse attention benchmarks."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Sparse attention benchmark config not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in {cfg_path}.")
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
            f"Unsupported dtype {dtype_name!r}. Expected float32, float16, or bfloat16."
        )
    dtype = mapping[key]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def generate_niah_workload(
    *,
    seq_len: int = 4096,
    num_heads: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 64,
    depths: tuple[float, ...] = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85),
    trials_per_depth: int = 3,
    needle_len: int = 8,
    select_block_size: int = 64,
    num_sink_tokens: int = 4,
    recent_window: int = 64,
    num_outlier_channels: int = 6,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> NIAHWorkload:
    """Generate a deterministic multi-depth Needle-in-a-Haystack GQA decode workload.

    Alternates block-interior and block-boundary-straddling needle placements across
    ``depths`` while embedding attention sinks, local recency correlation, partial-match
    haystack distractors, and persistent K-channel outliers.
    """
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be positive and divisible by num_kv_heads ({num_kv_heads})."
        )
    if seq_len < max(128, select_block_size * 2):
        raise ValueError(
            f"seq_len ({seq_len}) must be >= max(128, 2 * select_block_size={select_block_size * 2})."
        )
    if trials_per_depth <= 0:
        raise ValueError(f"trials_per_depth must be positive, got {trials_per_depth}.")
    if needle_len <= 0 or needle_len >= select_block_size:
        raise ValueError(f"needle_len ({needle_len}) must lie in [1, {select_block_size - 1}].")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_depths = len(depths)
    batch_size = n_depths * trials_per_depth
    n_sink = min(num_sink_tokens, seq_len // 8)
    n_recent = min(recent_window, seq_len // 4)
    n_out = min(max(1, num_outlier_channels), max(1, head_dim // 4))

    perm = torch.randperm(head_dim, generator=gen)
    out_idx = torch.sort(perm[:n_out]).values
    norm_mask = torch.ones(head_dim, dtype=torch.bool)
    norm_mask[out_idx] = False
    norm_idx = torch.nonzero(norm_mask, as_tuple=False).squeeze(-1)
    n_norm = int(norm_idx.numel())

    # 1. Contextual haystack with low-frequency RoPE-like temporal drift + V norm variance
    k = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), generator=gen) * 0.52
    v = torch.randn((batch_size, num_kv_heads, seq_len, head_dim), generator=gen) * 0.60
    t_axis = torch.linspace(0.0, 4.0 * math.pi, seq_len)
    drift_a = torch.randn((batch_size, num_kv_heads, 1, head_dim), generator=gen) * 0.20
    drift_b = torch.randn((batch_size, num_kv_heads, 1, head_dim), generator=gen) * 0.20
    k = (
        k
        + torch.sin(t_axis).view(1, 1, seq_len, 1) * drift_a
        + torch.cos(t_axis * 1.5).view(1, 1, seq_len, 1) * drift_b
    )

    tok_scales = torch.exp(
        torch.randn((batch_size, num_kv_heads, seq_len, 1), generator=gen) * 0.38
    ).clamp(0.5, 2.6)
    v = v * tok_scales

    # 2. Semantic subspace directions: sink, local recent, weak global summary
    sink_dir = F.normalize(torch.randn((batch_size, num_kv_heads, n_norm), generator=gen), dim=-1)
    recent_dir = F.normalize(torch.randn((batch_size, num_kv_heads, n_norm), generator=gen), dim=-1)
    global_dir = F.normalize(torch.randn((batch_size, num_kv_heads, n_norm), generator=gen), dim=-1)
    global_v = (
        F.normalize(torch.randn((batch_size, num_kv_heads, 1, head_dim), generator=gen), dim=-1)
        * 2.0
    )

    k[:, :, :, norm_idx] = k[:, :, :, norm_idx] + global_dir.unsqueeze(2) * 0.35
    v = v + global_v * 0.22

    scale_ref = math.sqrt(float(head_dim))
    log_s = math.log(max(seq_len, 16))
    q_gain = 6.0

    # Inject attention sink prefix (~14-18% softmax mass)
    if n_sink > 0:
        sink_k_gain = (log_s + 0.70) * scale_ref / q_gain
        k[:, :, :n_sink, norm_idx] = (
            sink_dir.unsqueeze(2) * sink_k_gain
            + torch.randn((batch_size, num_kv_heads, n_sink, n_norm), generator=gen) * 0.16
        )
        v[:, :, :n_sink, :] = (
            F.normalize(
                torch.randn((batch_size, num_kv_heads, n_sink, head_dim), generator=gen), dim=-1
            )
            * 5.2
        )

    # Inject local recency window (~8-15% softmax mass)
    if n_recent > 0:
        rec_k_gain = max(1.8, (log_s - 1.95) * scale_ref / q_gain)
        k[:, :, -n_recent:, norm_idx] = (
            recent_dir.unsqueeze(2) * rec_k_gain
            + torch.randn((batch_size, num_kv_heads, n_recent, n_norm), generator=gen) * 0.22
        )
        rec_v_base = (
            F.normalize(torch.randn((batch_size, num_kv_heads, 1, head_dim), generator=gen), dim=-1)
            * 4.2
        )
        v[:, :, -n_recent:, :] = (
            rec_v_base
            + torch.randn((batch_size, num_kv_heads, n_recent, head_dim), generator=gen) * 0.35
        )

    # 3. Embed distant multi-token passkey needles + realistic partial-match distractors
    q = torch.randn((batch_size, num_heads, 1, head_dim), generator=gen) * 0.16
    group = num_heads // num_kv_heads
    needle_gain = (log_s + 0.18) * scale_ref / q_gain
    num_blocks = seq_len // select_block_size
    safe_lo = max(n_sink + select_block_size // 2, select_block_size)
    safe_hi = max(safe_lo + needle_len, seq_len - max(n_recent, select_block_size) - needle_len - 8)

    sample_depths: list[float] = []
    needle_positions: list[int] = []
    boundary_flags: list[bool] = []

    for d_idx, d_frac in enumerate(depths):
        is_bnd = bool(d_idx % 2 == 1)
        for trial in range(trials_per_depth):
            b = d_idx * trials_per_depth + trial
            raw_pos = max(safe_lo, min(safe_hi, int(seq_len * d_frac)))
            if is_bnd and num_blocks >= 4:
                # Straddle a select_block_size boundary cleanly (half in blk j-1, half in blk j)
                blk_boundary = max(
                    select_block_size, (raw_pos // select_block_size) * select_block_size
                )
                pos = max(safe_lo, min(safe_hi, blk_boundary - needle_len // 2))
            else:
                # Interior of a selection block
                blk_start = (raw_pos // select_block_size) * select_block_size
                inner_off = min(select_block_size // 4, select_block_size - needle_len - 1)
                pos = max(safe_lo, min(safe_hi, blk_start + max(0, inner_off)))

            sample_depths.append(float(d_frac))
            needle_positions.append(int(pos))
            boundary_flags.append(is_bnd)

            n_dir = F.normalize(torch.randn((num_kv_heads, n_norm), generator=gen), dim=-1)
            n_val = F.normalize(torch.randn((num_kv_heads, head_dim), generator=gen), dim=-1) * 7.2
            k[b, :, pos : pos + needle_len, norm_idx] = (
                n_dir.unsqueeze(1) * needle_gain
                + torch.randn((num_kv_heads, needle_len, n_norm), generator=gen) * 0.16
            )
            v[b, :, pos : pos + needle_len, :] = n_val.unsqueeze(1)

            # Embed 3 moderate partial-match distractor spans in distinct interior blocks
            if num_blocks >= 6:
                dist_len = min(16, select_block_size // 2)
                for dist_i in range(3):
                    d_blk = ((pos // select_block_size) + 3 + dist_i * max(2, num_blocks // 5)) % (
                        num_blocks - 2
                    )
                    d_blk = max(1, d_blk)
                    d_pos = d_blk * select_block_size + select_block_size // 4
                    if (
                        abs(d_pos - pos) > select_block_size + 16
                        and d_pos + dist_len < seq_len - n_recent
                    ):
                        rand_orth = F.normalize(
                            torch.randn((num_kv_heads, n_norm), generator=gen), dim=-1
                        )
                        dist_dir = F.normalize(0.32 * n_dir + 0.947 * rand_orth, dim=-1)
                        k[b, :, d_pos : d_pos + dist_len, norm_idx] = (
                            dist_dir.unsqueeze(1) * (needle_gain * 0.65)
                            + torch.randn((num_kv_heads, dist_len, n_norm), generator=gen) * 0.22
                        )

            q_kv = q_gain * (
                1.12 * n_dir + 0.90 * sink_dir[b] + 0.80 * recent_dir[b] + 0.22 * global_dir[b]
            )
            q[b, :, 0, norm_idx] = (
                q_kv.repeat_interleave(group, dim=0)
                + torch.randn((num_heads, n_norm), generator=gen) * 0.12
            )

    # 4. Persistent K-channel outliers + sink outlier spikes (StreamingLLM / KIVI signature)
    signs = torch.where(
        torch.rand((batch_size, num_kv_heads, 1, n_out), generator=gen) > 0.5, 1.0, -1.0
    )
    mag = 12.0 + 6.0 * torch.rand((batch_size, num_kv_heads, 1, n_out), generator=gen)
    k[:, :, :, out_idx] = (
        signs * mag + torch.randn((batch_size, num_kv_heads, seq_len, n_out), generator=gen) * 0.85
    )
    if n_sink > 0:
        k[:, :, :n_sink, out_idx] = k[:, :, :n_sink, out_idx] + signs * 12.0
    q[:, :, :, out_idx] = torch.randn((batch_size, num_heads, 1, n_out), generator=gen) * 0.10

    return NIAHWorkload(
        q=q.to(device=device, dtype=dtype).contiguous(),
        k=k.to(device=device, dtype=dtype).contiguous(),
        v=v.to(device=device, dtype=dtype).contiguous(),
        depths=tuple(sample_depths),
        needle_positions=tuple(needle_positions),
        is_boundary_straddle=tuple(boundary_flags),
        needle_len=needle_len,
        num_sink_tokens=n_sink,
        recent_window=n_recent,
        outlier_channel_indices=tuple(int(i) for i in out_idx.tolist()),
    )


def _compute_active_kv_metrics(
    method: str,
    seq_len: int,
    nsa_cfg: NSAConfig,
) -> tuple[int, float, float]:
    """Return ``(active_kv_tokens_decode, decode_kv_reduction, prefill_kv_reduction)``."""
    stats = compute_nsa_sparsity_stats(seq_len, nsa_cfg)
    dense_prefill_avg = stats.dense_causal_pairs_per_query

    if method == "dense_sdpa":
        return seq_len, 1.0, 1.0

    if method == "sliding_window":
        active_dec = min(seq_len, nsa_cfg.window_size)
        return (
            active_dec,
            seq_len / float(max(active_dec, 1)),
            dense_prefill_avg / max(stats.sliding_kv_tokens_avg, 1e-9),
        )

    if method == "block_topk":
        n_slc = math.ceil(seq_len / nsa_cfg.select_block_size)
        fine_dec = min(seq_len, nsa_cfg.num_selected_blocks * nsa_cfg.select_block_size)
        active_dec = fine_dec + n_slc
        # Average causal past block-mean keys + selected fine tokens across prefill
        avg_past_blks = max(0.0, (n_slc - 1) / 2.0)
        prefill_eff = stats.selected_kv_tokens_avg + avg_past_blks
        return (
            active_dec,
            seq_len / float(max(active_dec, 1)),
            dense_prefill_avg / max(prefill_eff, 1e-9),
        )

    if method == "nsa_3branch":
        n_cmp = (
            ((seq_len - nsa_cfg.compress_block_size) // nsa_cfg.compress_stride) + 1
            if seq_len >= nsa_cfg.compress_block_size
            else 0
        )
        slc_dec = min(seq_len, nsa_cfg.num_selected_blocks * nsa_cfg.select_block_size)
        win_dec = min(seq_len, nsa_cfg.window_size)
        active_dec = n_cmp + slc_dec + win_dec
        return (
            active_dec,
            seq_len / float(max(active_dec, 1)),
            stats.kv_reduction_factor,
        )

    raise ValueError(f"Unknown sparse attention benchmark method: {method!r}.")


def _block_topk_selected_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    select_block_size: int,
    num_selected_blocks: int,
    num_initial_blocks: int,
    num_local_blocks: int,
) -> torch.Tensor:
    """Compute exact selected block indices for ``block_topk_attention`` (for recall auditing)."""
    batch, h_q, s_q, d_head = q.shape
    h_kv = k.shape[1]
    s_kv = k.shape[2]
    group = h_q // h_kv
    attn_scale = 1.0 / math.sqrt(float(d_head))
    n_slc = math.ceil(s_kv / select_block_size)
    pad_tokens = n_slc * select_block_size - s_kv
    device = q.device
    q_offset = s_kv - s_q

    k_pad = F.pad(k, (0, 0, 0, pad_tokens)) if pad_tokens > 0 else k
    k_blocks = k_pad.reshape(batch, h_kv, n_slc, select_block_size, d_head)
    blk_starts = torch.arange(n_slc, device=device, dtype=torch.long) * select_block_size
    blk_counts = torch.clamp(s_kv - blk_starts, min=1, max=select_block_size).to(k.dtype)
    k_block_mean = k_blocks.sum(dim=3) / blk_counts.view(1, 1, n_slc, 1)

    q_grouped = q.reshape(batch, h_kv, group, s_q, d_head)
    raw_logits = (
        torch.matmul(q_grouped, k_block_mean.unsqueeze(2).transpose(-2, -1)).float() * attn_scale
    )

    q_blocks = (
        (q_offset + torch.arange(s_q, device=device, dtype=torch.long)) // select_block_size
    )[:, None]
    blk_ids = torch.arange(n_slc, device=device, dtype=torch.long)[None, :]
    strictly_past = blk_ids < q_blocks
    has_past = strictly_past.any(dim=-1, keepdim=True)

    safe_logits = torch.where(
        has_past[None, None, None, :, :],
        raw_logits.masked_fill(~strictly_past[None, None, None, :, :], float("-inf")),
        torch.zeros_like(raw_logits),
    )
    block_probs = F.softmax(safe_logits, dim=-1) * has_past[None, None, None, :, :].to(
        raw_logits.dtype
    )
    group_scores = block_probs.sum(dim=2)
    sel_idx, _ = _select_blocks_from_group_scores(
        group_scores,
        seq_len=s_kv,
        select_block_size=select_block_size,
        num_selected_blocks=num_selected_blocks,
        num_initial_blocks=num_initial_blocks,
        num_local_blocks=num_local_blocks,
    )
    return sel_idx


def _compute_needle_block_recall(
    selected_indices: torch.Tensor,
    needle_positions: tuple[int, ...],
    needle_len: int,
    select_block_size: int,
    sample_indices: list[int] | None = None,
) -> float:
    """Fraction (%) of ``(sample, kv_head)`` pairs whose selected blocks cover the full needle."""
    sel_cpu = selected_indices.detach().cpu()
    b_total, h_kv = int(sel_cpu.shape[0]), int(sel_cpu.shape[1])
    rows = list(range(b_total)) if sample_indices is None else sample_indices
    hits = 0
    total = 0
    for b in rows:
        pos = needle_positions[b]
        first_blk = pos // select_block_size
        last_blk = (pos + needle_len - 1) // select_block_size
        target_blks = set(range(first_blk, last_blk + 1))
        for h in range(h_kv):
            picked = set(sel_cpu[b, h, 0].tolist())
            if target_blks.issubset(picked):
                hits += 1
            total += 1
    return (hits / float(max(total, 1))) * 100.0


def _compute_window_needle_recall(
    seq_len: int,
    window_size: int,
    needle_positions: tuple[int, ...],
    needle_len: int,
    sample_indices: list[int] | None = None,
) -> float:
    """Fraction (%) of samples whose needle span falls completely within the trailing window."""
    rows = list(range(len(needle_positions))) if sample_indices is None else sample_indices
    win_start = max(0, seq_len - window_size)
    hits = sum(1 for b in rows if needle_positions[b] >= win_start)
    return (hits / float(max(len(rows), 1))) * 100.0


def _output_fidelity(
    ref_out: torch.Tensor,
    cand_out: torch.Tensor,
    sample_indices: list[int] | None = None,
) -> tuple[float, float]:
    """Return ``(cosine_similarity, relative_l2_error)`` in float32."""
    if sample_indices is not None:
        ref_f = ref_out[sample_indices].float()
        cand_f = cand_out[sample_indices].float()
    else:
        ref_f = ref_out.float()
        cand_f = cand_out.float()
    cos_sim = float(F.cosine_similarity(ref_f, cand_f, dim=-1).mean().item())
    diff_norm = torch.linalg.vector_norm(ref_f - cand_f, ord=2, dim=-1)
    ref_norm = torch.linalg.vector_norm(ref_f, ord=2, dim=-1).clamp_min(1e-6)
    rel_l2 = float((diff_norm / ref_norm).mean().item())
    return cos_sim, rel_l2


def _calibrate_nsa_core(
    nsa_cfg: NSAConfig,
    *,
    seq_len: int,
    depths: tuple[float, ...],
    needle_len: int,
    num_sink_tokens: int,
    recent_window: int,
    num_outlier_channels: int,
    calib_steps: int,
    calib_lr: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> NSACoreAttention:
    """Build an ``NSACoreAttention`` and fit only its lightweight query gate on a disjoint seed."""
    seed_everything(seed)
    core_f32 = NSACoreAttention(nsa_cfg).to(device=device, dtype=torch.float32)

    if calib_steps > 0 and core_f32.query_gate is not None:
        calib_wl = generate_niah_workload(
            seq_len=seq_len,
            num_heads=nsa_cfg.num_heads,
            num_kv_heads=nsa_cfg.num_kv_heads,
            head_dim=nsa_cfg.resolved_head_dim,
            depths=depths,
            trials_per_depth=1,
            needle_len=needle_len,
            select_block_size=nsa_cfg.select_block_size,
            num_sink_tokens=num_sink_tokens,
            recent_window=recent_window,
            num_outlier_channels=num_outlier_channels,
            seed=seed + 7777 + seq_len,
            device=device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            ref_tr = dense_causal_sdpa(calib_wl.q, calib_wl.k, calib_wl.v)
            cmp_tr = core_f32.compress_kv(calib_wl.k, calib_wl.v)

        opt = torch.optim.AdamW(core_f32.query_gate.parameters(), lr=calib_lr)
        core_f32.train()
        for _ in range(calib_steps):
            opt.zero_grad()
            out_tr = core_f32(calib_wl.q, calib_wl.k, calib_wl.v, compressed_kv=cmp_tr).output
            loss = F.mse_loss(out_tr, ref_tr)
            loss.backward()
            opt.step()

    core = NSACoreAttention(nsa_cfg).to(device=device, dtype=dtype).eval()
    core.load_state_dict(
        {k: v.to(device=device, dtype=dtype) for k, v in core_f32.state_dict().items()}
    )
    return core


def _build_nsa_config(model_cfg: dict[str, Any], nsa_cfg: dict[str, Any]) -> NSAConfig:
    num_heads = int(model_cfg.get("num_heads", 32))
    num_kv_heads = int(model_cfg.get("num_kv_heads", 4))
    head_dim = int(model_cfg.get("head_dim", 64))
    return NSAConfig(
        hidden_dim=num_heads * head_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        compress_block_size=int(nsa_cfg.get("compress_block_size", 32)),
        compress_stride=int(nsa_cfg.get("compress_stride", 16)),
        select_block_size=int(nsa_cfg.get("select_block_size", 64)),
        num_selected_blocks=int(nsa_cfg.get("num_selected_blocks", 6)),
        num_initial_blocks=int(nsa_cfg.get("num_initial_blocks", 1)),
        num_local_blocks=int(nsa_cfg.get("num_local_blocks", 2)),
        window_size=int(nsa_cfg.get("window_size", 128)),
        compress_mode=str(nsa_cfg.get("compress_mode", "mlp_residual")),  # type: ignore[arg-type]
        query_chunk_size=int(nsa_cfg.get("query_chunk_size", 128)),
    )


def _profile_decode_method(
    method: str,
    *,
    q_lat: torch.Tensor,
    k_lat: torch.Tensor,
    v_lat: torch.Tensor,
    core: NSACoreAttention,
    cmp_lat: tuple[torch.Tensor, torch.Tensor],
    nsa_cfg: NSAConfig,
    device: torch.device,
    warmup_runs: int,
    timed_runs: int,
) -> Any:
    """Profile one decode attention method with synchronized wall-clock timing."""
    if method == "dense_sdpa":
        return profile_callable(
            lambda: dense_causal_sdpa(q_lat, k_lat, v_lat),
            device,
            warmup=warmup_runs,
            repeats=timed_runs,
        )
    if method == "sliding_window":
        return profile_callable(
            lambda: sliding_window_attention(q_lat, k_lat, v_lat, window_size=nsa_cfg.window_size),
            device,
            warmup=warmup_runs,
            repeats=timed_runs,
        )
    if method == "block_topk":
        return profile_callable(
            lambda: block_topk_attention(
                q_lat,
                k_lat,
                v_lat,
                select_block_size=nsa_cfg.select_block_size,
                num_selected_blocks=nsa_cfg.num_selected_blocks,
                num_initial_blocks=nsa_cfg.num_initial_blocks,
                num_local_blocks=nsa_cfg.num_local_blocks,
                query_chunk_size=nsa_cfg.query_chunk_size,
            ),
            device,
            warmup=warmup_runs,
            repeats=timed_runs,
        )
    if method == "nsa_3branch":
        return profile_callable(
            lambda: core(q_lat, k_lat, v_lat, compressed_kv=cmp_lat),
            device,
            warmup=warmup_runs,
            repeats=timed_runs,
        )
    raise ValueError(f"Unknown Suite A method: {method!r}.")


def _run_suite_a_and_b(
    *,
    model_cfg: dict[str, Any],
    nsa_raw_cfg: dict[str, Any],
    nsa_cfg: NSAConfig,
    suite_a_cfg: dict[str, Any],
    suite_b_cfg: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    warmup_runs: int,
    timed_runs: int,
) -> tuple[
    dict[str, Any],
    list[SparseAttnScalingRecord],
    dict[str, Any],
    list[NIAHDepthRecord],
    NSACoreAttention,
    NIAHWorkload,
    torch.Tensor,
]:
    """Run Suite A (Decode Scaling) & Suite B (NIAH Depth Profile), returning primary S core & workload."""
    batch_size = int(model_cfg.get("batch_size", 16))
    num_heads = nsa_cfg.num_heads
    num_kv_heads = nsa_cfg.num_kv_heads
    head_dim = nsa_cfg.resolved_head_dim

    seq_lens = [int(s) for s in suite_a_cfg.get("seq_lens", [1024, 2048, 4096])]
    methods = [str(m) for m in suite_a_cfg.get("methods", SUITE_A_DEFAULT_METHODS)]

    suite_b_seq = int(suite_b_cfg.get("seq_len", max(seq_lens)))
    depths = tuple(
        float(d) for d in suite_b_cfg.get("depths", [0.10, 0.25, 0.40, 0.55, 0.70, 0.85])
    )
    trials_per_depth = int(suite_b_cfg.get("trials_per_depth", 3))
    needle_len = int(suite_b_cfg.get("needle_len", 8))
    num_sink_tokens = int(suite_b_cfg.get("num_sink_tokens", 4))
    recent_window = int(suite_b_cfg.get("recent_window", 64))
    num_outlier_channels = int(suite_b_cfg.get("num_outlier_channels", 6))

    calib_steps = int(nsa_raw_cfg.get("gate_calib_steps", 45))
    calib_lr = float(nsa_raw_cfg.get("gate_calib_lr", 0.05))

    suite_a_records: list[SparseAttnScalingRecord] = []
    suite_b_records: list[NIAHDepthRecord] = []
    suite_b_meta: dict[str, Any] = {}

    primary_core: NSACoreAttention | None = None
    primary_wl: NIAHWorkload | None = None
    primary_ref_out: torch.Tensor | None = None

    all_seq_lens = list(seq_lens)
    if suite_b_seq not in all_seq_lens:
        all_seq_lens.append(suite_b_seq)

    for seq_len in all_seq_lens:
        core = _calibrate_nsa_core(
            nsa_cfg,
            seq_len=seq_len,
            depths=depths,
            needle_len=needle_len,
            num_sink_tokens=num_sink_tokens,
            recent_window=recent_window,
            num_outlier_channels=num_outlier_channels,
            calib_steps=calib_steps,
            calib_lr=calib_lr,
            seed=seed,
            device=device,
            dtype=dtype,
        )

        # Build deterministic NIAH evaluation workload for fidelity & recall
        wl = generate_niah_workload(
            seq_len=seq_len,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            depths=depths,
            trials_per_depth=trials_per_depth,
            needle_len=needle_len,
            select_block_size=nsa_cfg.select_block_size,
            num_sink_tokens=num_sink_tokens,
            recent_window=recent_window,
            num_outlier_channels=num_outlier_channels,
            seed=seed + 100 + seq_len,
            device=device,
            dtype=dtype,
        )

        with torch.inference_mode():
            ref_out = dense_causal_sdpa(wl.q, wl.k, wl.v)
            win_out = sliding_window_attention(wl.q, wl.k, wl.v, window_size=nsa_cfg.window_size)
            topk_out = block_topk_attention(
                wl.q,
                wl.k,
                wl.v,
                select_block_size=nsa_cfg.select_block_size,
                num_selected_blocks=nsa_cfg.num_selected_blocks,
                num_initial_blocks=nsa_cfg.num_initial_blocks,
                num_local_blocks=nsa_cfg.num_local_blocks,
                query_chunk_size=nsa_cfg.query_chunk_size,
            )
            topk_idx = _block_topk_selected_indices(
                wl.q,
                wl.k,
                select_block_size=nsa_cfg.select_block_size,
                num_selected_blocks=nsa_cfg.num_selected_blocks,
                num_initial_blocks=nsa_cfg.num_initial_blocks,
                num_local_blocks=nsa_cfg.num_local_blocks,
            )
            cmp_wl = core.compress_kv(wl.k, wl.v)
            nsa_res = core(wl.q, wl.k, wl.v, compressed_kv=cmp_wl, return_details=True)

        assert nsa_res.selected_block_indices is not None
        method_outputs: dict[str, torch.Tensor] = {
            "dense_sdpa": ref_out,
            "sliding_window": win_out,
            "block_topk": topk_out,
            "nsa_3branch": nsa_res.output,
        }
        method_recalls: dict[str, float] = {
            "dense_sdpa": 100.0,
            "sliding_window": _compute_window_needle_recall(
                seq_len, nsa_cfg.window_size, wl.needle_positions, wl.needle_len
            ),
            "block_topk": _compute_needle_block_recall(
                topk_idx, wl.needle_positions, wl.needle_len, nsa_cfg.select_block_size
            ),
            "nsa_3branch": _compute_needle_block_recall(
                nsa_res.selected_block_indices,
                wl.needle_positions,
                wl.needle_len,
                nsa_cfg.select_block_size,
            ),
        }

        if seq_len in seq_lens:
            # Batched long-context cached decode timing tensors (B, H, 1, D) vs (B, H_kv, S, D)
            seed_everything(seed + 500 + seq_len)
            q_lat = torch.randn((batch_size, num_heads, 1, head_dim), device=device, dtype=dtype)
            k_lat = torch.randn(
                (batch_size, num_kv_heads, seq_len, head_dim), device=device, dtype=dtype
            )
            v_lat = torch.randn(
                (batch_size, num_kv_heads, seq_len, head_dim), device=device, dtype=dtype
            )
            with torch.inference_mode():
                cmp_lat = core.compress_kv(k_lat, v_lat)
                timings = {
                    m: _profile_decode_method(
                        m,
                        q_lat=q_lat,
                        k_lat=k_lat,
                        v_lat=v_lat,
                        core=core,
                        cmp_lat=cmp_lat,
                        nsa_cfg=nsa_cfg,
                        device=device,
                        warmup_runs=warmup_runs,
                        timed_runs=timed_runs,
                    )
                    for m in methods
                }

            dense_ms = timings["dense_sdpa"].median_ms if "dense_sdpa" in timings else 1.0
            for m in methods:
                lat = timings[m]
                active_dec, dec_red, pref_red = _compute_active_kv_metrics(m, seq_len, nsa_cfg)
                cos_sim, rel_l2 = _output_fidelity(ref_out, method_outputs[m])
                suite_a_records.append(
                    SparseAttnScalingRecord(
                        seq_len=seq_len,
                        method=m,
                        display_name=METHOD_DISPLAY.get(m, m),
                        decode_median_ms=lat.median_ms,
                        decode_p95_ms=lat.p95_ms,
                        decode_speedup=dense_ms / max(lat.median_ms, 1e-6),
                        active_kv_tokens_decode=active_dec,
                        decode_kv_reduction=dec_red,
                        prefill_kv_reduction=pref_red,
                        attn_cosine_sim=cos_sim,
                        attn_rel_l2_err=rel_l2,
                        needle_recall_pct=method_recalls[m],
                        peak_memory_mb=lat.peak_memory_mb,
                    )
                )

        if seq_len == suite_b_seq:
            primary_core = core
            primary_wl = wl
            primary_ref_out = ref_out

            # Measure baseline Dense SDPA mass breakdown (needle vs sink vs local recent)
            with torch.inference_mode():
                k_exp = wl.k.float().repeat_interleave(nsa_cfg.gqa_group_size, dim=1)
                logits = torch.matmul(wl.q.float(), k_exp.transpose(-2, -1)) / math.sqrt(
                    float(head_dim)
                )
                probs = F.softmax(logits, dim=-1)
                needle_mass = float(
                    np.mean(
                        [
                            probs[b, :, 0, p : p + wl.needle_len].sum(dim=-1).mean().item()
                            for b, p in enumerate(wl.needle_positions)
                        ]
                    )
                )
                sink_mass = (
                    float(probs[:, :, 0, : wl.num_sink_tokens].sum(dim=-1).mean().item())
                    if wl.num_sink_tokens > 0
                    else 0.0
                )
                rec_mass = (
                    float(probs[:, :, 0, -wl.recent_window :].sum(dim=-1).mean().item())
                    if wl.recent_window > 0
                    else 0.0
                )

            gate_means = (
                nsa_res.gates.float().mean(dim=(0, 1, 2)).tolist()
                if nsa_res.gates is not None
                else [0.0, 0.0, 0.0]
            )
            suite_b_meta = {
                "seq_len": seq_len,
                "depths_pct": [round(d * 100) for d in depths],
                "trials_per_depth": trials_per_depth,
                "needle_len": needle_len,
                "select_block_size": nsa_cfg.select_block_size,
                "dense_needle_mass_pct": round(needle_mass * 100.0, 2),
                "dense_sink_mass_pct": round(sink_mass * 100.0, 2),
                "dense_recent_mass_pct": round(rec_mass * 100.0, 2),
                "nsa_mean_gates": {
                    "compressed": round(float(gate_means[0]), 4),
                    "selected": round(float(gate_means[1]), 4),
                    "sliding": round(float(gate_means[2]), 4),
                },
            }

            for d_idx, d_frac in enumerate(depths):
                sample_rows = [d_idx * trials_per_depth + t for t in range(trials_per_depth)]
                placement = "boundary" if wl.is_boundary_straddle[sample_rows[0]] else "interior"
                for m in methods:
                    cos_sim, rel_l2 = _output_fidelity(
                        ref_out, method_outputs[m], sample_indices=sample_rows
                    )
                    if m == "dense_sdpa":
                        rec_pct = 100.0
                    elif m == "sliding_window":
                        rec_pct = _compute_window_needle_recall(
                            seq_len,
                            nsa_cfg.window_size,
                            wl.needle_positions,
                            wl.needle_len,
                            sample_indices=sample_rows,
                        )
                    elif m == "block_topk":
                        rec_pct = _compute_needle_block_recall(
                            topk_idx,
                            wl.needle_positions,
                            wl.needle_len,
                            nsa_cfg.select_block_size,
                            sample_indices=sample_rows,
                        )
                    else:
                        rec_pct = _compute_needle_block_recall(
                            nsa_res.selected_block_indices,
                            wl.needle_positions,
                            wl.needle_len,
                            nsa_cfg.select_block_size,
                            sample_indices=sample_rows,
                        )

                    suite_b_records.append(
                        NIAHDepthRecord(
                            depth_pct=round(d_frac * 100),
                            placement=placement,
                            method=m,
                            display_name=METHOD_DISPLAY.get(m, m),
                            attn_cosine_sim=cos_sim,
                            attn_rel_l2_err=rel_l2,
                            needle_recall_pct=rec_pct,
                        )
                    )

    assert primary_core is not None and primary_wl is not None and primary_ref_out is not None
    suite_a_meta = {
        "batch_size": batch_size,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "seq_lens": seq_lens,
        "compress_block_size": nsa_cfg.compress_block_size,
        "compress_stride": nsa_cfg.compress_stride,
        "select_block_size": nsa_cfg.select_block_size,
        "num_selected_blocks": nsa_cfg.num_selected_blocks,
        "num_initial_blocks": nsa_cfg.num_initial_blocks,
        "num_local_blocks": nsa_cfg.num_local_blocks,
        "window_size": nsa_cfg.window_size,
    }
    return (
        suite_a_meta,
        suite_a_records,
        suite_b_meta,
        suite_b_records,
        primary_core,
        primary_wl,
        primary_ref_out,
    )


def _run_suite_c(
    *,
    model_cfg: dict[str, Any],
    suite_c_cfg: dict[str, Any],
    nsa_cfg: NSAConfig,
    core: NSACoreAttention,
    wl: NIAHWorkload,
    ref_out: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[dict[str, Any], list[NSAKVCoDesignRecord]]:
    """Run Suite C: Joint NSA 3-Branch x Sink-KIVI Co-Design Synergy Frontier."""
    num_layers = int(model_cfg.get("num_layers", 16))
    seq_len = int(wl.k.shape[2])
    group_size = int(suite_c_cfg.get("group_size", nsa_cfg.select_block_size))
    num_sink_tokens = int(suite_c_cfg.get("num_sink_tokens", wl.num_sink_tokens))
    recent_window = int(suite_c_cfg.get("recent_window", wl.recent_window))
    methods = [str(m) for m in suite_c_cfg.get("methods", SUITE_C_DEFAULT_METHODS)]

    _, nsa_decode_sparsity, _ = _compute_active_kv_metrics("nsa_3branch", seq_len, nsa_cfg)
    mib = 1024.0 * 1024.0
    batch_wl = int(wl.k.shape[0])

    records: list[NSAKVCoDesignRecord] = []
    with torch.inference_mode():
        # Per-sequence 16-layer FP16 baseline bytes for consistent serving KV accounting
        base_single_seq_bytes = (
            2 * nsa_cfg.num_kv_heads * seq_len * nsa_cfg.resolved_head_dim * 2 * num_layers
        )

        for key in methods:
            if key not in CODESIGN_DISPLAY:
                raise ValueError(f"Unknown Suite C co-design method: {key!r}.")
            label, short_label, attn_kind, qmethod = CODESIGN_DISPLAY[key]

            if qmethod == "fp16_baseline":
                qzr = build_kv_quantizer(qmethod)
            elif qmethod.startswith("sink_"):
                qzr = build_kv_quantizer(
                    qmethod,
                    group_size=group_size,
                    num_sink_tokens=num_sink_tokens,
                    recent_window=recent_window,
                )
            else:
                qzr = build_kv_quantizer(qmethod, group_size=group_size)

            cache = QuantizedKVCache(qzr)
            cache.prefill(wl.k, wl.v)
            k_dq, v_dq = cache.materialize(dtype=dtype)

            if attn_kind == "dense":
                cand_out = dense_causal_sdpa(wl.q, k_dq, v_dq)
                rec_pct = 100.0
                active_sparsity = 1.0
            else:
                cmp_dq = core.compress_kv(k_dq, v_dq)
                nsa_res = core(wl.q, k_dq, v_dq, compressed_kv=cmp_dq, return_details=True)
                assert nsa_res.selected_block_indices is not None
                cand_out = nsa_res.output
                rec_pct = _compute_needle_block_recall(
                    nsa_res.selected_block_indices,
                    wl.needle_positions,
                    wl.needle_len,
                    nsa_cfg.select_block_size,
                )
                active_sparsity = nsa_decode_sparsity

            cos_sim, rel_l2 = _output_fidelity(ref_out, cand_out)
            # Single-sequence 16-layer KV footprint (normalize by batch_wl)
            per_seq_bytes = (cache.memory_bytes() / float(batch_wl)) * num_layers
            kv_mb = per_seq_bytes / mib
            storage_comp = cache.compression_ratio()
            kv_red_pct = (1.0 - per_seq_bytes / float(max(base_single_seq_bytes, 1))) * 100.0
            eff_bw_red = storage_comp * active_sparsity
            qcfg = qzr.config

            records.append(
                NSAKVCoDesignRecord(
                    method=key,
                    label=label,
                    short_label=short_label,
                    attention_kind=attn_kind,
                    quant_method=qmethod,
                    quant_bits=16 if not qcfg.enabled else qcfg.bits,
                    effective_bits=cache.effective_bits_per_elem(),
                    kv_mb=kv_mb,
                    kv_reduction_pct=kv_red_pct,
                    storage_compression_ratio=storage_comp,
                    active_kv_sparsity_ratio=active_sparsity,
                    effective_decode_bw_reduction=eff_bw_red,
                    attn_cosine_sim=cos_sim,
                    attn_rel_l2_err=rel_l2,
                    needle_recall_pct=rec_pct,
                )
            )

    meta = {
        "seq_len": seq_len,
        "num_layers": num_layers,
        "num_heads": nsa_cfg.num_heads,
        "num_kv_heads": nsa_cfg.num_kv_heads,
        "head_dim": nsa_cfg.resolved_head_dim,
        "group_size": group_size,
        "num_sink_tokens": num_sink_tokens,
        "recent_window": recent_window,
        "nsa_decode_active_sparsity": round(nsa_decode_sparsity, 3),
    }
    return meta, records


def run_sparse_attention_benchmark(
    config: dict[str, Any],
    *,
    device_override: str | None = None,
    generate_plots: bool = True,
    root_dir: str | Path | None = None,
) -> SparseAttnBenchmarkReport:
    """Execute Suite A (Decode Scaling), Suite B (NIAH Profile) & Suite C (NSA x Sink-KIVI)."""
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    hw_cfg = config.get("hardware", {})
    device = resolve_device(device_override or str(hw_cfg.get("device", "auto")))
    dtype = _resolve_dtype(str(hw_cfg.get("dtype", "float16")), device)
    device_info = collect_device_info(device)

    prof_cfg = config.get("profiling", {})
    warmup_runs = int(prof_cfg.get("warmup_runs", 6))
    timed_runs = int(prof_cfg.get("timed_runs", 20))

    model_cfg = config.get("model", {})
    nsa_raw_cfg = config.get("nsa", {})
    nsa_cfg = _build_nsa_config(model_cfg, nsa_raw_cfg)
    suite_a_cfg = config.get("suite_a", {})
    suite_b_cfg = config.get("suite_b", {})
    suite_c_cfg = config.get("suite_c", {})

    (
        suite_a_meta,
        suite_a_records,
        suite_b_meta,
        suite_b_records,
        primary_core,
        primary_wl,
        primary_ref_out,
    ) = _run_suite_a_and_b(
        model_cfg=model_cfg,
        nsa_raw_cfg=nsa_raw_cfg,
        nsa_cfg=nsa_cfg,
        suite_a_cfg=suite_a_cfg,
        suite_b_cfg=suite_b_cfg,
        device=device,
        dtype=dtype,
        seed=seed,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )

    suite_c_meta, suite_c_records = _run_suite_c(
        model_cfg=model_cfg,
        suite_c_cfg=suite_c_cfg,
        nsa_cfg=nsa_cfg,
        core=primary_core,
        wl=primary_wl,
        ref_out=primary_ref_out,
        dtype=dtype,
    )

    hw_meta = device_info.to_dict()
    hw_meta["dtype"] = str(dtype).replace("torch.", "")

    report = SparseAttnBenchmarkReport(
        suite_name=str(config.get("suite_name", "sparse_attn_local")),
        hardware=hw_meta,
        config={
            "seed": seed,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "model": model_cfg,
            "nsa": nsa_raw_cfg,
        },
        suite_a_meta=suite_a_meta,
        suite_a_records=suite_a_records,
        suite_b_meta=suite_b_meta,
        suite_b_records=suite_b_records,
        suite_c_meta=suite_c_meta,
        suite_c_records=suite_c_records,
    )

    out_cfg = config.get("outputs", {})
    base_dir = Path(root_dir) if root_dir is not None else Path.cwd()

    json_rel = out_cfg.get("json_path")
    if json_rel:
        report.save_json(base_dir / json_rel)

    if generate_plots:
        chart_rel = out_cfg.get("chart_path")
        if chart_rel:
            render_sparse_attention_frontier_chart(report, base_dir / chart_rel)

    return report


def _setup_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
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


def render_sparse_attention_frontier_chart(
    report: SparseAttnBenchmarkReport,
    output_path: str | Path,
) -> Path:
    """Render publication-grade 300-DPI 3-panel NSA scaling, NIAH & Sink-KIVI co-design figure."""
    _setup_matplotlib_style()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.4, 9.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 0.96],
        width_ratios=[1.0, 1.05],
        hspace=0.36,
        wspace=0.22,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # ── Panel A: Long-Context Decode Latency Scaling (S = 1024 -> 4096) ──────────
    ax_a.set_facecolor("#F8FAFC")
    seq_lens = sorted({r.seq_len for r in report.suite_a_records})
    x_idx_a = np.arange(len(seq_lens), dtype=float)
    by_sm = {(r.seq_len, r.method): r for r in report.suite_a_records}

    method_styles: list[tuple[str, str, dict[str, Any]]] = [
        (
            "dense_sdpa",
            "Dense SDPA (O(S) KV read)",
            {"color": "#475569", "marker": "s", "ls": "-", "lw": 2.3, "ms": 7.0, "z": 4},
        ),
        (
            "nsa_3branch",
            "NSA 3-Branch (Ours)",
            {"color": "#2563EB", "marker": "o", "ls": "-", "lw": 2.8, "ms": 8.2, "z": 6},
        ),
        (
            "block_topk",
            "Block Top-K (Mean-Pool)",
            {"color": "#7C3AED", "marker": "D", "ls": "--", "lw": 2.1, "ms": 6.8, "z": 5},
        ),
        (
            "sliding_window",
            f"Sliding Window (w={report.suite_a_meta.get('window_size', 128)})",
            {"color": "#EA580C", "marker": "^", "ls": ":", "lw": 2.1, "ms": 7.2, "z": 3},
        ),
    ]

    max_ms = max((r.decode_median_ms for r in report.suite_a_records), default=10.0)
    for m_key, m_label, st in method_styles:
        pts = [by_sm[(s, m_key)] for s in seq_lens if (s, m_key) in by_sm]
        if not pts:
            continue
        xs = [x_idx_a[seq_lens.index(p.seq_len)] for p in pts]
        ys = [p.decode_median_ms for p in pts]
        ax_a.plot(
            xs,
            ys,
            label=m_label,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            markersize=st["ms"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.9,
            zorder=st["z"],
        )

    # Direct clean value annotations at the longest context point
    if seq_lens:
        s_max = seq_lens[-1]
        x_end = x_idx_a[-1]
        if (s_max, "dense_sdpa") in by_sm:
            r_d = by_sm[(s_max, "dense_sdpa")]
            ax_a.text(
                x_end - 0.04,
                r_d.decode_median_ms + max_ms * 0.035,
                f"{r_d.decode_median_ms:.2f} ms (1.0×)",
                ha="right",
                va="bottom",
                fontsize=8.1,
                fontweight="bold",
                color="#334155",
            )
        if (s_max, "nsa_3branch") in by_sm:
            r_n = by_sm[(s_max, "nsa_3branch")]
            ax_a.annotate(
                f"NSA @ S={s_max}\n"
                f"{r_n.decode_median_ms:.2f} ms ({r_n.decode_speedup:.2f}× speedup)\n"
                f"{r_n.decode_kv_reduction:.2f}× fewer active KV",
                xy=(x_end, r_n.decode_median_ms),
                xytext=(max(0.75, x_end - 0.88), max_ms * 0.40),
                fontsize=8.0,
                fontweight="bold",
                color="#1E3A8A",
                bbox={
                    "boxstyle": "round,pad=0.34",
                    "facecolor": "#EFF6FF",
                    "edgecolor": "#2563EB",
                    "lw": 1.15,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#2563EB",
                    "lw": 1.35,
                    "connectionstyle": "arc3,rad=-0.16",
                },
                zorder=10,
            )
        if (s_max, "sliding_window") in by_sm:
            r_w = by_sm[(s_max, "sliding_window")]
            ax_a.text(
                x_end - 0.04,
                r_w.decode_median_ms + max_ms * 0.025,
                f"{r_w.decode_median_ms:.2f} ms ({r_w.decode_speedup:.1f}×, 0% NIAH)",
                ha="right",
                va="bottom",
                fontsize=7.7,
                color="#C2410C",
            )

    sa = report.suite_a_meta
    ax_a.set_xticks(x_idx_a)
    ax_a.set_xticklabels([f"S = {s}" for s in seq_lens], fontsize=9.2)
    ax_a.set_xlim(-0.20, max(0.20, x_idx_a[-1] + 0.28) if len(x_idx_a) else 1.0)
    ax_a.set_ylim(0.0, max_ms * 1.18)
    ax_a.set_xlabel("Cached Context Length (Tokens)")
    ax_a.set_ylabel("Batched Decode Latency (ms, Lower is Better ↓)")
    ax_a.set_title(
        f"A. Long-Context Decode Latency Scaling (B={sa.get('batch_size')}, "
        f"{sa.get('num_heads')}:{sa.get('num_kv_heads')} GQA)",
        pad=10,
    )
    ax_a.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper left", fontsize=8.2, framealpha=0.96)

    # ── Panel B: Needle-in-a-Haystack Depth & Boundary-Straddling Profile ────────
    ax_b.set_facecolor("#F8FAFC")
    depths_pct = sorted({r.depth_pct for r in report.suite_b_records})
    x_idx_b = np.arange(len(depths_pct), dtype=float)
    by_dm = {(r.depth_pct, r.method): r for r in report.suite_b_records}
    placement_by_d = {r.depth_pct: r.placement for r in report.suite_b_records}

    ax_b.axhspan(
        0.95,
        1.02,
        color="#DBEAFE",
        alpha=0.52,
        zorder=0,
        label="High-Fidelity Band (Cos ≥ 0.95)",
    )
    ax_b.axhline(1.0, color="#64748B", linestyle="-", linewidth=1.0, alpha=0.65, zorder=1)

    # Soft shaded vertical strips highlight 64-token selection-block boundary straddles
    for idx_d, dp in enumerate(depths_pct):
        if placement_by_d.get(dp) == "boundary":
            ax_b.axvspan(idx_d - 0.34, idx_d + 0.34, color="#EDE9FE", alpha=0.55, zorder=0)

    depth_curves: list[tuple[str, str, dict[str, Any]]] = [
        (
            "nsa_3branch",
            "NSA 3-Branch (Ours)",
            {"color": "#2563EB", "marker": "o", "ls": "-", "lw": 2.8, "ms": 8.0, "z": 6},
        ),
        (
            "block_topk",
            "Block Top-K (l'=64)",
            {"color": "#7C3AED", "marker": "D", "ls": "--", "lw": 2.2, "ms": 6.8, "z": 5},
        ),
        (
            "sliding_window",
            f"Sliding Window (w={sa.get('window_size', 128)})",
            {"color": "#EA580C", "marker": "^", "ls": ":", "lw": 2.2, "ms": 7.2, "z": 4},
        ),
    ]

    for m_key, m_label, st in depth_curves:
        pts = [by_dm[(dp, m_key)] for dp in depths_pct if (dp, m_key) in by_dm]
        if not pts:
            continue
        xs = [x_idx_b[depths_pct.index(p.depth_pct)] for p in pts]
        ys = [p.attn_cosine_sim for p in pts]
        ax_b.plot(
            xs,
            ys,
            label=m_label,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            markersize=st["ms"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.9,
            zorder=st["z"],
        )

    # Compute mean NIAH metrics at Suite B seq_len for crisp summary box in mid whitespace
    nsa_b = [r for r in report.suite_b_records if r.method == "nsa_3branch"]
    topk_b = [r for r in report.suite_b_records if r.method == "block_topk"]
    win_b = [r for r in report.suite_b_records if r.method == "sliding_window"]
    if nsa_b and topk_b and win_b:
        nsa_cos_m = float(np.mean([r.attn_cosine_sim for r in nsa_b]))
        nsa_rec_m = float(np.mean([r.needle_recall_pct for r in nsa_b]))
        topk_cos_m = float(np.mean([r.attn_cosine_sim for r in topk_b]))
        topk_rec_m = float(np.mean([r.needle_recall_pct for r in topk_b]))
        win_cos_m = float(np.mean([r.attn_cosine_sim for r in win_b]))
        summary_txt = (
            f"S={report.suite_b_meta.get('seq_len')} Mean NIAH Summary\n"
            f"• NSA 3-Branch: Cos={nsa_cos_m:.4f} · Recall={nsa_rec_m:.1f}%\n"
            f"• Block Top-K:   Cos={topk_cos_m:.4f} · Recall={topk_rec_m:.1f}%\n"
            f"• Sliding Win:   Cos={win_cos_m:.4f} · Recall=0.0%"
        )
        ax_b.text(
            0.025,
            0.46,
            summary_txt,
            transform=ax_b.transAxes,
            fontsize=7.8,
            color="#0F172A",
            va="center",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.36",
                "facecolor": "#FFFFFF",
                "edgecolor": "#CBD5E1",
                "lw": 1.0,
                "alpha": 0.96,
            },
            zorder=9,
        )

    x_labels_b = [
        f"{dp}%*" if placement_by_d.get(dp) == "boundary" else f"{dp}%" for dp in depths_pct
    ]
    ax_b.set_xticks(x_idx_b)
    ax_b.set_xticklabels(x_labels_b, fontsize=9.0)
    ax_b.set_xlim(-0.45, max(0.45, x_idx_b[-1] + 0.45) if len(x_idx_b) else 1.0)
    ax_b.set_ylim(-0.04, 1.13)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Needle Depth in Context (* = 64-Token Block Boundary Straddle)")
    ax_b.set_ylabel("Attention Output Cosine Similarity vs. Dense ↑")
    ax_b.set_title(
        f"B. Needle-in-a-Haystack Fidelity Across Depths (S={report.suite_b_meta.get('seq_len')}, "
        f"{report.suite_b_meta.get('needle_len')}-Tok Passkey)",
        pad=10,
    )
    ax_b.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(
        loc="center right",
        bbox_to_anchor=(0.985, 0.46),
        fontsize=7.9,
        framealpha=0.96,
        ncol=1,
    )

    # ── Panel C: Joint NSA 3-Branch x Sink-KIVI Co-Design Frontier (Dual-Axis) ───
    ax_c.set_facecolor("#F8FAFC")
    recs_c = list(report.suite_c_records)
    x_pos_c = np.arange(len(recs_c), dtype=float)
    kv_mbs = [r.kv_mb for r in recs_c]
    coss = [r.attn_cosine_sim for r in recs_c]
    x_labels_c = [r.short_label for r in recs_c]

    bar_colors: list[str] = []
    for rec in recs_c:
        if rec.quant_method == "fp16_baseline":
            bar_colors.append("#94A3B8" if rec.attention_kind == "dense" else "#64748B")
        elif rec.quant_method.startswith("naive_"):
            bar_colors.append("#F87171" if rec.quant_bits == 4 else "#DC2626")
        elif rec.quant_bits == 4:
            bar_colors.append("#2563EB")
        else:
            bar_colors.append("#0D9488")

    bars = ax_c.bar(
        x_pos_c,
        kv_mbs,
        width=0.50,
        color=bar_colors,
        edgecolor="#FFFFFF",
        linewidth=1.0,
        alpha=0.92,
        zorder=3,
    )

    max_kv = max(kv_mbs, default=32.0)
    ax_c.set_ylim(0.0, max_kv * 1.62)
    ax_c.set_xticks(x_pos_c)
    ax_c.set_xticklabels(x_labels_c, fontsize=8.9)
    ax_c.set_ylabel(
        f"{report.suite_c_meta.get('num_layers', 16)}-Layer Stored KV Cache (MiB) ↓",
        color="#1E293B",
    )
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_c.spines["top"].set_visible(False)

    for bar, rec in zip(bars, recs_c, strict=True):
        is_sweet = rec.method == "nsa_sink_kivi_int4"
        is_max = rec.method == "nsa_sink_kivi_int2"
        txt_col = "#1E3A8A" if is_sweet else ("#0F766E" if is_max else "#0F172A")
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            rec.kv_mb + max_kv * 0.024,
            f"{rec.kv_mb:.1f} MiB\n({rec.effective_decode_bw_reduction:.1f}× eff. BW)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if (is_sweet or is_max) else "normal",
            color=txt_col,
            zorder=5,
        )

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color("#EA580C")
    ax_c2.spines["right"].set_linewidth(1.15)
    # Lift y2=0 slightly above short bar labels so collapsed points never overlap bar text
    ax_c2.set_ylim(-0.24, 1.32)
    ax_c2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c2.set_ylabel("Long-Range NIAH Attention Cos Sim ↑", color="#C2410C")
    ax_c2.tick_params(axis="y", colors="#C2410C")

    ax_c2.plot(
        x_pos_c,
        coss,
        color="#EA580C",
        marker="o",
        linewidth=2.4,
        markersize=7.6,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.9,
        zorder=8,
    )

    naive2_idx = next((i for i, r in enumerate(recs_c) if r.method == "nsa_naive_int2"), None)
    has_naive2_callout = bool(naive2_idx is not None and recs_c[naive2_idx].attn_cosine_sim < 0.55)

    for idx_c, (xv, cv, rec) in enumerate(zip(x_pos_c, coss, recs_c, strict=True)):
        # Skip duplicate small pill when the red collapse callout box already labels this point
        if has_naive2_callout and idx_c == naive2_idx:
            continue
        if rec.method == "nsa_naive_int4":
            y_txt = cv - 0.068
            va_txt = "top"
        else:
            y_txt = cv + 0.058
            va_txt = "bottom"
        ax_c2.text(
            xv,
            y_txt,
            f"Cos {cv:.4f}",
            ha="center",
            va=va_txt,
            fontsize=7.8,
            fontweight="bold",
            color="#9A3412",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "#FFF7ED",
                "edgecolor": "#FDBA74",
                "lw": 0.7,
                "alpha": 0.96,
            },
            zorder=10,
        )

    # Highlight Pareto Sweet Spot (NSA x Sink-KIVI 4-bit) in guaranteed open mid-center whitespace
    sweet_idx = next((i for i, r in enumerate(recs_c) if r.method == "nsa_sink_kivi_int4"), None)
    if sweet_idx is not None:
        sr = recs_c[sweet_idx]
        ax_c.annotate(
            f"Co-Design Sweet Spot (G=64 = l')\n"
            f"{sr.storage_compression_ratio:.2f}× KV Storage × {sr.active_kv_sparsity_ratio:.2f}× NSA Sparsity\n"
            f"= {sr.effective_decode_bw_reduction:.1f}× Eff. Decode BW · Recall={sr.needle_recall_pct:.1f}%",
            xy=(sweet_idx, sr.kv_mb + max_kv * 0.24),
            xytext=(max(1.55, sweet_idx - 1.12), max_kv * 0.72),
            fontsize=8.0,
            fontweight="bold",
            color="#1E3A8A",
            bbox={
                "boxstyle": "round,pad=0.34",
                "facecolor": "#EFF6FF",
                "edgecolor": "#2563EB",
                "lw": 1.15,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#2563EB",
                "lw": 1.35,
                "connectionstyle": "arc3,rad=0.12",
            },
            zorder=11,
        )

    # Highlight Naive 2-bit outlier collapse cleanly in open whitespace directly above the dip
    if has_naive2_callout and naive2_idx is not None:
        nr = recs_c[naive2_idx]
        ax_c2.annotate(
            f"Outlier Collapse\nCos = {nr.attn_cosine_sim:.4f}",
            xy=(naive2_idx, nr.attn_cosine_sim + 0.025),
            xytext=(naive2_idx, nr.attn_cosine_sim + 0.42),
            ha="center",
            fontsize=7.9,
            fontweight="bold",
            color="#991B1B",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#FEF2F2",
                "edgecolor": "#DC2626",
                "lw": 1.0,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#DC2626",
                "lw": 1.25,
            },
            zorder=11,
        )

    sc = report.suite_c_meta
    ax_c.set_title(
        f"C. Joint NSA 3-Branch × Sink-KIVI Co-Design Frontier "
        f"(S={sc.get('seq_len')}, {sc.get('num_layers')}-Layer GQA, Group Size G={sc.get('group_size')} = Select Block l')",
        pad=10,
    )

    legend_handles_c = [
        mpatches.Patch(color="#94A3B8", label="FP16 KV Cache"),
        mpatches.Patch(color="#2563EB", label="Sink-KIVI 4-bit (Ours)"),
        mpatches.Patch(color="#0D9488", label="Sink-KIVI 2-bit (Ours)"),
        mpatches.Patch(color="#DC2626", label="Naive Per-Token (Ablation)"),
        plt.Line2D(
            [0],
            [0],
            color="#EA580C",
            marker="o",
            lw=2.2,
            markersize=6.5,
            label="NIAH Attention Cos Sim",
        ),
    ]
    ax_c.legend(
        handles=legend_handles_c,
        loc="upper right",
        fontsize=8.0,
        ncol=3,
        framealpha=0.96,
    )

    hw = report.hardware
    cfg = report.config
    fig.suptitle(
        "Antares Lab · Native Sparse Attention (NSA) Scaling, NIAH Retrieval & Sink-KIVI Co-Design",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.978,
    )
    footer = (
        f"Real Measured Benchmark · {hw.get('device_name')} · PyTorch {hw.get('torch_version')} · "
        f"{hw.get('dtype')} · GQA (H_q={sa.get('num_heads')}, H_kv={sa.get('num_kv_heads')}, "
        f"D_head={sa.get('head_dim')}) · NSA (l={sa.get('compress_block_size')}, "
        f"d={sa.get('compress_stride')}, l'={sa.get('select_block_size')}, "
        f"n={sa.get('num_selected_blocks')}, w={sa.get('window_size')}) · "
        f"Warmup={cfg.get('warmup_runs')}, Timed={cfg.get('timed_runs')} · Seed={cfg.get('seed')}"
    )
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=8.3, color="#475569")

    fig.subplots_adjust(left=0.06, right=0.935, top=0.905, bottom=0.092)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
