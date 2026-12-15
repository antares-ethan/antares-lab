"""KV-cache quantization ablation & joint DivMerge x Sink-KIVI co-design benchmark suite."""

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

from antares_lab.core import (
    collect_device_info,
    profile_callable,
    resolve_device,
    seed_everything,
)
from antares_lab.generative.kv_quant.attention import (
    QuantizedKVCache,
    decode_attention_with_kv_cache,
    evaluate_attention_fidelity,
    generate_realistic_kv_workload,
)
from antares_lab.generative.kv_quant.quantizer import build_kv_quantizer
from antares_lab.generative.vision_token_pruning import (
    DivMergePruner,
    TokenBudget,
    VLMPrefillStack,
    generate_structured_visual_scene,
)

SUITE_A_DEFAULT_METHODS: list[str] = [
    "fp16_baseline",
    "naive_token_int4",
    "naive_token_int2",
    "kivi_int4",
    "kivi_int2",
    "sink_kivi_int4",
    "sink_kivi_int2",
]

METHOD_DISPLAY: dict[str, str] = {
    "fp16_baseline": "FP16 Baseline",
    "naive_token_int4": "Naive Per-Token 4-bit",
    "naive_token_int2": "Naive Per-Token 2-bit",
    "kivi_int4": "KIVI 4-bit (No Sink)",
    "kivi_int2": "KIVI 2-bit (No Sink)",
    "sink_kivi_int4": "Sink-KIVI 4-bit (Ours)",
    "sink_kivi_int2": "Sink-KIVI 2-bit (Ours)",
}


@dataclass(frozen=True)
class KVQuantAblationRecord:
    """One measured method in Suite A (Long-Context KV Quantization Ablation)."""

    method: str
    display_name: str
    bits: int
    group_size: int
    num_sink_tokens: int
    recent_window: int
    key_quant_axis: str
    value_quant_axis: str
    effective_bits: float
    kv_mb: float
    compression_ratio: float
    attn_cosine_sim: float
    attn_rel_l2_err: float
    attn_kl_div: float
    quant_ms: float
    dequant_attn_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "display_name": self.display_name,
            "bits": self.bits,
            "group_size": self.group_size,
            "num_sink_tokens": self.num_sink_tokens,
            "recent_window": self.recent_window,
            "key_quant_axis": self.key_quant_axis,
            "value_quant_axis": self.value_quant_axis,
            "effective_bits": round(self.effective_bits, 3),
            "kv_mb": round(self.kv_mb, 4),
            "compression_ratio": round(self.compression_ratio, 3),
            "attn_cosine_sim": round(self.attn_cosine_sim, 5),
            "attn_rel_l2_err": round(self.attn_rel_l2_err, 5),
            "attn_kl_div": round(self.attn_kl_div, 5),
            "quant_ms": round(self.quant_ms, 4),
            "dequant_attn_ms": round(self.dequant_attn_ms, 4),
        }


@dataclass(frozen=True)
class CoDesignFrontierRecord:
    """One measured operating point in Suite B (Joint DivMerge x Sink-KIVI Co-Design)."""

    label: str
    short_label: str
    keep_ratio: float
    quant_method: str
    quant_bits: int
    visual_tokens: int
    total_kv_tokens: int
    effective_bits: float
    kv_mb: float
    kv_reduction_pct: float
    total_compression_ratio: float
    query_attn_cosine_sim: float
    query_attn_rel_l2_err: float
    prefill_e2e_ms: float
    prefill_speedup: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "short_label": self.short_label,
            "keep_ratio": self.keep_ratio,
            "quant_method": self.quant_method,
            "quant_bits": self.quant_bits,
            "visual_tokens": self.visual_tokens,
            "total_kv_tokens": self.total_kv_tokens,
            "effective_bits": round(self.effective_bits, 3),
            "kv_mb": round(self.kv_mb, 4),
            "kv_reduction_pct": round(self.kv_reduction_pct, 2),
            "total_compression_ratio": round(self.total_compression_ratio, 3),
            "query_attn_cosine_sim": round(self.query_attn_cosine_sim, 5),
            "query_attn_rel_l2_err": round(self.query_attn_rel_l2_err, 5),
            "prefill_e2e_ms": round(self.prefill_e2e_ms, 4),
            "prefill_speedup": round(self.prefill_speedup, 3),
        }


@dataclass
class KVQuantBenchmarkReport:
    """Complete reproducible KV quantization and co-design benchmark report."""

    suite_name: str
    hardware: dict[str, Any]
    config: dict[str, Any]
    suite_a_meta: dict[str, Any]
    suite_a_records: list[KVQuantAblationRecord] = field(default_factory=list)
    suite_b_meta: dict[str, Any] = field(default_factory=dict)
    suite_b_records: list[CoDesignFrontierRecord] = field(default_factory=list)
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
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    def to_markdown_suite_a(self) -> str:
        header = [
            "| Method | Eff. Bits | KV Cache (MiB) | Compression | Attn Cos Sim ↑ | Rel L2 Err ↓ | Attn KL Div ↓ | Quant (ms) | Dequant+Attn (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [
            f"| `{r.method}` | {r.effective_bits:.2f} | {r.kv_mb:.2f} | "
            f"**{r.compression_ratio:.2f}×** | {r.attn_cosine_sim:.5f} | "
            f"{r.attn_rel_l2_err:.5f} | {r.attn_kl_div:.5f} | "
            f"{r.quant_ms:.3f} | {r.dequant_attn_ms:.3f} |"
            for r in self.suite_a_records
        ]
        return "\n".join(header + rows)

    def to_markdown_suite_b(self) -> str:
        header = [
            "| Co-Design Configuration | KV Tokens | Eff. Bits | KV Cache (MiB) | Total KV Comp. | Query Attn Cos ↑ | Rel L2 Err ↓ | Prefill E2E (ms) | Prefill Speedup |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [
            f"| {r.label} | {r.total_kv_tokens} | {r.effective_bits:.2f} | "
            f"{r.kv_mb:.2f} (-{r.kv_reduction_pct:.1f}%) | **{r.total_compression_ratio:.2f}×** | "
            f"{r.query_attn_cosine_sim:.5f} | {r.query_attn_rel_l2_err:.5f} | "
            f"{r.prefill_e2e_ms:.2f} | {r.prefill_speedup:.2f}× |"
            for r in self.suite_b_records
        ]
        return "\n".join(header + rows)


def load_kv_quant_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file for KV quantization benchmarks."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"KV quantization benchmark config not found: {cfg_path}")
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


def _run_suite_a(
    cfg: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    warmup_runs: int,
    timed_runs: int,
) -> tuple[dict[str, Any], list[KVQuantAblationRecord]]:
    """Run Suite A: Long-Context KV Quantization Ablation across all 7 methods."""
    batch_size = int(cfg.get("batch_size", 1))
    seq_len = int(cfg.get("seq_len", 2048))
    num_heads = int(cfg.get("num_heads", 16))
    num_kv_heads = int(cfg.get("num_kv_heads", 4))
    head_dim = int(cfg.get("head_dim", 64))
    num_layers = int(cfg.get("num_layers", 16))
    num_queries = int(cfg.get("num_queries", 16))
    group_size = int(cfg.get("group_size", 32))
    num_sink_tokens = int(cfg.get("num_sink_tokens", 4))
    recent_window = int(cfg.get("recent_window", 32))
    num_outlier_channels = int(cfg.get("num_outlier_channels", 6))
    methods = [str(m) for m in cfg.get("methods", SUITE_A_DEFAULT_METHODS)]

    workload = generate_realistic_kv_workload(
        batch_size=batch_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        num_queries=num_queries,
        num_sink_tokens=num_sink_tokens,
        recent_window=recent_window,
        num_outlier_channels=num_outlier_channels,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    ref_quantizer = build_kv_quantizer("fp16_baseline")
    ref_cache = QuantizedKVCache(ref_quantizer)
    ref_cache.prefill(workload.k, workload.v)
    ref_out, ref_probs = decode_attention_with_kv_cache(workload.q, ref_cache)

    n_sink = workload.num_sink_tokens
    n_rec = workload.recent_window
    sink_mass = float(ref_probs[..., :n_sink].sum(dim=-1).mean().item()) if n_sink > 0 else 0.0
    rec_mass = float(ref_probs[..., -n_rec:].sum(dim=-1).mean().item()) if n_rec > 0 else 0.0
    mid_mass = max(0.0, 1.0 - sink_mass - rec_mass)

    records: list[KVQuantAblationRecord] = []
    mib = 1024.0 * 1024.0

    for method in methods:
        if method == "fp16_baseline":
            qzr = build_kv_quantizer(method)
        elif method.startswith("sink_"):
            qzr = build_kv_quantizer(
                method,
                group_size=group_size,
                num_sink_tokens=num_sink_tokens,
                recent_window=recent_window,
            )
        else:
            qzr = build_kv_quantizer(method, group_size=group_size)

        cache = QuantizedKVCache(qzr)
        cache.prefill(workload.k, workload.v)
        cand_out, cand_probs = decode_attention_with_kv_cache(workload.q, cache)
        fidelity = evaluate_attention_fidelity(ref_out, ref_probs, cand_out, cand_probs)

        quant_stats = profile_callable(
            lambda q_obj=qzr, k_t=workload.k, v_t=workload.v: q_obj.quantize(k_t, v_t),
            device,
            warmup=warmup_runs,
            repeats=timed_runs,
        )
        attn_stats = profile_callable(
            lambda q_t=workload.q, c_obj=cache: decode_attention_with_kv_cache(q_t, c_obj),
            device,
            warmup=warmup_runs,
            repeats=timed_runs,
        )

        kv_mb = (cache.memory_bytes() * num_layers) / mib
        qcfg = qzr.config
        records.append(
            KVQuantAblationRecord(
                method=method,
                display_name=METHOD_DISPLAY.get(method, method),
                bits=16 if not qcfg.enabled else qcfg.bits,
                group_size=qcfg.group_size,
                num_sink_tokens=qcfg.num_sink_tokens,
                recent_window=qcfg.recent_window,
                key_quant_axis=qcfg.key_quant_axis,
                value_quant_axis=qcfg.value_quant_axis,
                effective_bits=cache.effective_bits_per_elem(),
                kv_mb=kv_mb,
                compression_ratio=cache.compression_ratio(),
                attn_cosine_sim=fidelity.cosine_sim,
                attn_rel_l2_err=fidelity.rel_l2_err,
                attn_kl_div=fidelity.kl_div,
                quant_ms=quant_stats.median_ms,
                dequant_attn_ms=attn_stats.median_ms,
            )
        )

    meta = {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_layers": num_layers,
        "num_queries": num_queries,
        "group_size": group_size,
        "num_sink_tokens": num_sink_tokens,
        "recent_window": recent_window,
        "baseline_sink_mass_pct": round(sink_mass * 100.0, 2),
        "baseline_mid_mass_pct": round(mid_mass * 100.0, 2),
        "baseline_recent_mass_pct": round(rec_mass * 100.0, 2),
    }
    return meta, records


def _run_suite_b(
    cfg: dict[str, Any],
    div_merge_cfg: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    warmup_runs: int,
    timed_runs: int,
) -> tuple[dict[str, Any], list[CoDesignFrontierRecord]]:
    """Run Suite B: Joint DivMerge (Vision Token Pruning) x Sink-KIVI Co-Design Frontier."""
    batch_size = int(cfg.get("batch_size", 1))
    grid_size = int(cfg.get("grid_size", 32))
    hidden_dim = int(cfg.get("hidden_dim", 1024))
    num_layers = int(cfg.get("num_layers", 16))
    num_heads = int(cfg.get("num_heads", 16))
    num_kv_heads = int(cfg.get("num_kv_heads", 4))
    mlp_ratio = float(cfg.get("mlp_ratio", 4.0))
    num_probe_queries = int(cfg.get("num_probe_queries", 24))
    group_size = int(cfg.get("group_size", 64))
    num_sink_tokens = int(cfg.get("num_sink_tokens", 4))
    recent_window = int(cfg.get("recent_window", 8))
    head_dim = hidden_dim // num_heads
    kv_dim = num_kv_heads * head_dim

    scene = generate_structured_visual_scene(
        batch_size=batch_size,
        grid_size=grid_size,
        hidden_dim=hidden_dim,
        num_probe_queries=num_probe_queries,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    pruner = DivMergePruner(
        saliency_weight=float(div_merge_cfg.get("saliency_weight", 0.55)),
        merge_threshold=float(div_merge_cfg.get("merge_threshold", 0.35)),
        merge_alpha=float(div_merge_cfg.get("merge_alpha", 1.0)),
        diversity_rounds=int(div_merge_cfg.get("diversity_rounds", 8)),
        density_weight=float(div_merge_cfg.get("density_weight", 0.30)),
    )
    prefill_stack = (
        VLMPrefillStack(
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )

    # Deterministic GQA KV projections with realistic persistent K-channel outlier gains
    # (SmoothQuant/KIVI equivalence: K scaled by g_d, Q scaled by 1/g_d).
    gen = torch.Generator(device="cpu").manual_seed(seed + 100)
    proj_k, _ = torch.linalg.qr(torch.randn((hidden_dim, kv_dim), generator=gen))
    proj_v, _ = torch.linalg.qr(torch.randn((hidden_dim, kv_dim), generator=gen))

    channel_gain = torch.ones((1, num_kv_heads, 1, head_dim), dtype=torch.float32)
    n_out = min(4, max(1, head_dim // 8))
    for h_kv in range(num_kv_heads):
        out_idx = torch.randperm(head_dim, generator=gen)[:n_out]
        channel_gain[0, h_kv, 0, out_idx] = 6.0 + 4.0 * torch.rand((n_out,), generator=gen)

    # Scale projection gain proportional to sqrt(D / D_head) so GQA cross-attention stays sharp.
    proj_scale = 2.8 * math.sqrt((hidden_dim / float(head_dim)) / 16.0)
    q_kv = (
        (scene.probe_queries.float().cpu() @ proj_k)
        .reshape(batch_size, num_probe_queries, num_kv_heads, head_dim)
        .transpose(1, 2)
    )
    q_kv = (q_kv * proj_scale) / channel_gain
    kv_repeat = num_heads // num_kv_heads
    q_full = q_kv.repeat_interleave(kv_repeat, dim=1)
    q_full = (q_full + torch.randn(q_full.shape, generator=gen) * 0.05).to(
        device=device, dtype=dtype
    )

    # BOS / system attention-sink prefix tokens prepended ahead of the visual token prefix
    sink_dir = F.normalize(q_kv.mean(dim=2, keepdim=True), dim=-1)
    sink_k = (
        sink_dir * 4.5
        + torch.randn((batch_size, num_kv_heads, num_sink_tokens, head_dim), generator=gen) * 0.15
    ) * channel_gain
    sink_v = (
        F.normalize(
            torch.randn((batch_size, num_kv_heads, num_sink_tokens, head_dim), generator=gen),
            dim=-1,
        )
        * 1.6
    )

    sink_k = sink_k.to(device=device, dtype=dtype).contiguous()
    sink_v = sink_v.to(device=device, dtype=dtype).contiguous()
    proj_k_dev = proj_k.to(device=device, dtype=dtype)
    proj_v_dev = proj_v.to(device=device, dtype=dtype)
    gain_dev = channel_gain.to(device=device, dtype=dtype)

    def _project_kv(vis_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_v = int(vis_tokens.shape[1])
        k_vis = (
            (vis_tokens @ proj_k_dev)
            .reshape(batch_size, seq_v, num_kv_heads, head_dim)
            .transpose(1, 2)
            * proj_scale
            * gain_dev
        )
        v_vis = (vis_tokens @ proj_v_dev).reshape(
            batch_size, seq_v, num_kv_heads, head_dim
        ).transpose(1, 2) * 2.0
        return (
            torch.cat((sink_k, k_vis), dim=2).contiguous(),
            torch.cat((sink_v, v_vis), dim=2).contiguous(),
        )

    combinations: list[tuple[str, str, float, str]] = [
        ("Baseline (100% Tokens · FP16)", "Baseline\nFP16", 1.0, "fp16_baseline"),
        ("DivMerge 50% · FP16", "DivMerge 50%\nFP16", 0.50, "fp16_baseline"),
        ("Sink-KIVI 4-bit (100% Tokens)", "100% Tok\nSink-KIVI 4b", 1.0, "sink_kivi_int4"),
        ("DivMerge 50% × Sink-KIVI 4-bit", "DM 50%\n× 4-bit", 0.50, "sink_kivi_int4"),
        ("DivMerge 25% × Sink-KIVI 4-bit", "DM 25%\n× 4-bit", 0.25, "sink_kivi_int4"),
        ("DivMerge 50% × Sink-KIVI 2-bit", "DM 50%\n× 2-bit", 0.50, "sink_kivi_int2"),
        ("DivMerge 25% × Sink-KIVI 2-bit", "DM 25%\n× 2-bit", 0.25, "sink_kivi_int2"),
    ]

    # Cache DivMerge pruning outputs and prefill latencies per keep_ratio so shared ratios are consistent.
    pruned_cache: dict[float, tuple[torch.Tensor, torch.Tensor | None]] = {}
    prefill_ms_by_ratio: dict[float, float] = {}

    for ratio in sorted({c[2] for c in combinations}, reverse=True):
        if ratio >= 1.0:
            pruned_cache[ratio] = (scene.tokens, None)
            stats = profile_callable(
                lambda tok=scene.tokens: prefill_stack(tok),
                device,
                warmup=warmup_runs,
                repeats=timed_runs,
            )
            prefill_ms_by_ratio[ratio] = stats.median_ms
        else:
            budget = TokenBudget(keep_ratio=ratio)
            pout = pruner.prune(
                scene.tokens,
                budget,
                attention_scores=scene.attention_scores,
                spatial_shape=scene.spatial_shape,
            )
            sink_ones = torch.ones(
                (batch_size, num_sink_tokens), device=device, dtype=pout.token_weights.dtype
            )
            full_weights = torch.cat((sink_ones, pout.token_weights), dim=1)
            pruned_cache[ratio] = (pout.tokens, full_weights)

            def _run_pruned_prefill(b: TokenBudget = budget) -> torch.Tensor:
                out_p = pruner.prune(
                    scene.tokens,
                    b,
                    attention_scores=scene.attention_scores,
                    spatial_shape=scene.spatial_shape,
                )
                return prefill_stack(out_p.tokens, token_weights=out_p.token_weights)

            stats = profile_callable(
                _run_pruned_prefill,
                device,
                warmup=warmup_runs,
                repeats=timed_runs,
            )
            prefill_ms_by_ratio[ratio] = stats.median_ms

    base_prefill_ms = prefill_ms_by_ratio[1.0]
    mib = 1024.0 * 1024.0

    ref_out: torch.Tensor | None = None
    base_bytes_all_layers: int | None = None
    baseline_sink_mass = 0.0
    records: list[CoDesignFrontierRecord] = []

    for label, short_label, ratio, qmethod in combinations:
        vis_tokens, token_weights = pruned_cache[ratio]
        k_t, v_t = _project_kv(vis_tokens)

        if qmethod == "fp16_baseline":
            qzr = build_kv_quantizer(qmethod)
        else:
            qzr = build_kv_quantizer(
                qmethod,
                group_size=group_size,
                num_sink_tokens=num_sink_tokens,
                recent_window=recent_window,
            )

        cache = QuantizedKVCache(qzr)
        cache.prefill(k_t, v_t)
        attn_out, attn_probs = decode_attention_with_kv_cache(
            q_full, cache, token_weights=token_weights
        )

        total_bytes = cache.memory_bytes() * num_layers
        if base_bytes_all_layers is None:
            base_bytes_all_layers = total_bytes
            ref_out = attn_out
            baseline_sink_mass = float(attn_probs[..., :num_sink_tokens].sum(dim=-1).mean().item())

        assert ref_out is not None
        ref_f = ref_out.float()
        cand_f = attn_out.float()
        cos_sim = float(F.cosine_similarity(ref_f, cand_f, dim=-1).mean().item())
        diff_norm = torch.linalg.vector_norm(ref_f - cand_f, ord=2, dim=-1)
        ref_norm = torch.linalg.vector_norm(ref_f, ord=2, dim=-1).clamp_min(1e-6)
        rel_l2 = float((diff_norm / ref_norm).mean().item())

        kv_mb = total_bytes / mib
        total_comp = base_bytes_all_layers / float(max(total_bytes, 1))
        kv_red_pct = (1.0 - total_bytes / float(base_bytes_all_layers)) * 100.0
        pf_ms = prefill_ms_by_ratio[ratio]
        pf_speedup = base_prefill_ms / max(pf_ms, 1e-6)
        qcfg = qzr.config

        records.append(
            CoDesignFrontierRecord(
                label=label,
                short_label=short_label,
                keep_ratio=ratio,
                quant_method=qmethod,
                quant_bits=16 if not qcfg.enabled else qcfg.bits,
                visual_tokens=int(vis_tokens.shape[1]),
                total_kv_tokens=cache.total_tokens,
                effective_bits=cache.effective_bits_per_elem(),
                kv_mb=kv_mb,
                kv_reduction_pct=kv_red_pct,
                total_compression_ratio=total_comp,
                query_attn_cosine_sim=cos_sim,
                query_attn_rel_l2_err=rel_l2,
                prefill_e2e_ms=pf_ms,
                prefill_speedup=pf_speedup,
            )
        )

    meta = {
        "grid_size": grid_size,
        "visual_seq_len": grid_size * grid_size,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_probe_queries": num_probe_queries,
        "group_size": group_size,
        "num_sink_tokens": num_sink_tokens,
        "recent_window": recent_window,
        "baseline_sink_mass_pct": round(baseline_sink_mass * 100.0, 2),
    }
    return meta, records


def run_kv_quant_benchmark(
    config: dict[str, Any],
    *,
    device_override: str | None = None,
    generate_plots: bool = True,
    root_dir: str | Path | None = None,
) -> KVQuantBenchmarkReport:
    """Execute Suite A (Long-Context KV Quantization) & Suite B (DivMerge x Sink-KIVI Co-Design)."""
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    hw_cfg = config.get("hardware", {})
    device = resolve_device(device_override or str(hw_cfg.get("device", "auto")))
    dtype = _resolve_dtype(str(hw_cfg.get("dtype", "float16")), device)
    device_info = collect_device_info(device)

    prof_cfg = config.get("profiling", {})
    warmup_runs = int(prof_cfg.get("warmup_runs", 6))
    timed_runs = int(prof_cfg.get("timed_runs", 20))

    suite_a_cfg = config.get("suite_a", {})
    suite_b_cfg = config.get("suite_b", {})
    div_merge_cfg = config.get("div_merge", {})

    with torch.inference_mode():
        suite_a_meta, suite_a_records = _run_suite_a(
            suite_a_cfg,
            device=device,
            dtype=dtype,
            seed=seed,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        suite_b_meta, suite_b_records = _run_suite_b(
            suite_b_cfg,
            div_merge_cfg,
            device=device,
            dtype=dtype,
            seed=seed,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )

    hw_meta = device_info.to_dict()
    hw_meta["dtype"] = str(dtype).replace("torch.", "")

    report = KVQuantBenchmarkReport(
        suite_name=str(config.get("suite_name", "kv_quant_local")),
        hardware=hw_meta,
        config={
            "seed": seed,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "suite_a": suite_a_meta,
            "suite_b": suite_b_meta,
            "div_merge": div_merge_cfg,
        },
        suite_a_meta=suite_a_meta,
        suite_a_records=suite_a_records,
        suite_b_meta=suite_b_meta,
        suite_b_records=suite_b_records,
    )

    out_cfg = config.get("outputs", {})
    base_dir = Path(root_dir) if root_dir is not None else Path.cwd()

    json_rel = out_cfg.get("json_path")
    if json_rel:
        report.save_json(base_dir / json_rel)

    if generate_plots:
        chart_rel = out_cfg.get("chart_path")
        if chart_rel:
            render_kv_quant_codesign_chart(report, base_dir / chart_rel)

    return report


def _setup_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.3,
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


def render_kv_quant_codesign_chart(
    report: KVQuantBenchmarkReport,
    output_path: str | Path,
) -> Path:
    """Render publication-grade 300-DPI 2-panel KV Quantization & Joint Co-Design figure."""
    _setup_matplotlib_style()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(15.4, 6.3),
        dpi=300,
        gridspec_kw={"width_ratios": [1.02, 1.18], "wspace": 0.25},
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ── Panel A: Long-Context KV Quantization (Compression Ratio vs Attn Cosine Sim) ──
    ax_a.set_facecolor("#F8FAFC")
    by_method = {r.method: r for r in report.suite_a_records}
    base_rec = by_method.get("fp16_baseline")

    ax_a.axhspan(
        0.99,
        1.015,
        color="#DBEAFE",
        alpha=0.58,
        zorder=0,
        label="High-Fidelity Band (Cos ≥ 0.99)",
    )

    families: list[tuple[str, list[str], dict[str, Any]]] = [
        (
            "Sink-KIVI (Ours)",
            ["fp16_baseline", "sink_kivi_int4", "sink_kivi_int2"],
            {
                "color": "#2563EB",
                "marker": "o",
                "linestyle": "-",
                "linewidth": 2.7,
                "markersize": 8.4,
                "zorder": 6,
            },
        ),
        (
            "KIVI (No Sink/Recent)",
            ["fp16_baseline", "kivi_int4", "kivi_int2"],
            {
                "color": "#7C3AED",
                "marker": "D",
                "linestyle": "--",
                "linewidth": 2.1,
                "markersize": 7.0,
                "zorder": 4,
            },
        ),
        (
            "Naive Per-Token",
            ["fp16_baseline", "naive_token_int4", "naive_token_int2"],
            {
                "color": "#DC2626",
                "marker": "X",
                "linestyle": ":",
                "linewidth": 2.1,
                "markersize": 7.8,
                "zorder": 3,
            },
        ),
    ]

    for fam_label, keys, style in families:
        pts = [by_method[k] for k in keys if k in by_method]
        if not pts:
            continue
        xs = [p.compression_ratio for p in pts]
        ys = [p.attn_cosine_sim for p in pts]
        ax_a.plot(
            xs,
            ys,
            label=fam_label,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            markersize=style["markersize"],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.9,
            zorder=style["zorder"],
        )

    if base_rec is not None:
        ax_a.scatter(
            [base_rec.compression_ratio],
            [base_rec.attn_cosine_sim],
            s=78,
            color="#0F172A",
            edgecolors="#FFFFFF",
            linewidths=1.0,
            zorder=7,
        )
        ax_a.text(
            base_rec.compression_ratio + 0.05,
            base_rec.attn_cosine_sim - 0.038,
            "FP16\n(1.0×)",
            fontsize=8.0,
            fontweight="bold",
            color="#0F172A",
            ha="left",
            va="top",
        )

    max_comp_a = max((r.compression_ratio for r in report.suite_a_records), default=5.5)
    min_cos_a = min((r.attn_cosine_sim for r in report.suite_a_records), default=0.5)
    y_lo_a = max(0.0, math.floor((min_cos_a - 0.08) * 20.0) / 20.0)
    y_hi_a = 1.115

    # Carefully positioned callout boxes in open whitespace with zero overlap
    if "sink_kivi_int4" in by_method:
        s4 = by_method["sink_kivi_int4"]
        ax_a.annotate(
            f"Sink-KIVI 4-bit ({s4.effective_bits:.2f}b)\n"
            f"{s4.compression_ratio:.2f}× · Cos = {s4.attn_cosine_sim:.4f}",
            xy=(s4.compression_ratio, s4.attn_cosine_sim),
            xytext=(1.12, 1.042),
            fontsize=7.9,
            fontweight="bold",
            color="#1E3A8A",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#EFF6FF",
                "edgecolor": "#2563EB",
                "lw": 1.0,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#2563EB",
                "lw": 1.2,
                "connectionstyle": "arc3,rad=-0.12",
            },
            zorder=10,
        )

    if "sink_kivi_int2" in by_method:
        s2 = by_method["sink_kivi_int2"]
        ax_a.annotate(
            f"Sink-KIVI 2-bit ({s2.effective_bits:.2f}b)\n"
            f"{s2.compression_ratio:.2f}× KV · Cos = {s2.attn_cosine_sim:.4f}\n"
            f"KL = {s2.attn_kl_div:.4f}",
            xy=(s2.compression_ratio, s2.attn_cosine_sim),
            xytext=(max(3.35, s2.compression_ratio - 1.50), 1.032),
            fontsize=8.0,
            fontweight="bold",
            color="#1E3A8A",
            bbox={
                "boxstyle": "round,pad=0.34",
                "facecolor": "#EFF6FF",
                "edgecolor": "#2563EB",
                "lw": 1.2,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#2563EB",
                "lw": 1.35,
                "connectionstyle": "arc3,rad=-0.14",
            },
            zorder=11,
        )

    if "kivi_int2" in by_method:
        k2 = by_method["kivi_int2"]
        ax_a.annotate(
            f"KIVI 2-bit (No Sink)\nCos = {k2.attn_cosine_sim:.3f} · KL = {k2.attn_kl_div:.3f}",
            xy=(k2.compression_ratio, k2.attn_cosine_sim),
            xytext=(max(2.95, k2.compression_ratio - 2.15), k2.attn_cosine_sim - 0.085),
            fontsize=7.8,
            color="#5B21B6",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#F5F3FF",
                "edgecolor": "#7C3AED",
                "lw": 0.9,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#7C3AED",
                "lw": 1.15,
                "connectionstyle": "arc3,rad=0.14",
            },
            zorder=9,
        )

    if "naive_token_int2" in by_method:
        n2 = by_method["naive_token_int2"]
        ax_a.annotate(
            f"Naive Per-Token 2-bit\nCos = {n2.attn_cosine_sim:.3f} (outlier collapse)",
            xy=(n2.compression_ratio, n2.attn_cosine_sim),
            xytext=(max(2.65, n2.compression_ratio - 2.55), n2.attn_cosine_sim + 0.075),
            fontsize=7.9,
            color="#991B1B",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#FEF2F2",
                "edgecolor": "#DC2626",
                "lw": 0.95,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#DC2626",
                "lw": 1.15,
                "connectionstyle": "arc3,rad=-0.12",
            },
            zorder=9,
        )

    seq_a = report.suite_a_meta.get("seq_len", 2048)
    ax_a.set_xlim(0.75, max_comp_a + 0.45)
    ax_a.set_ylim(y_lo_a, y_hi_a)
    ax_a.set_yticks(
        [round(v, 2) for v in np.arange(max(0.4, math.ceil(y_lo_a * 10) / 10), 1.01, 0.1)]
    )
    ax_a.set_xlabel("Measured KV-Cache Compression Ratio (× vs. FP16) →")
    ax_a.set_ylabel("GQA Attention Output Cosine Similarity ↑")
    ax_a.set_title(
        f"A. Long-Context KV Quantization (S={seq_a}, G={report.suite_a_meta.get('group_size', 32)})",
        pad=10,
    )
    ax_a.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower left", fontsize=8.4, framealpha=0.96)

    # ── Panel B: Joint DivMerge x Sink-KIVI Co-Design Frontier (Dual-Axis) ───────
    ax_b.set_facecolor("#F8FAFC")
    ordered_b = sorted(report.suite_b_records, key=lambda r: r.total_compression_ratio)
    x_pos = np.arange(len(ordered_b))
    kv_mbs = [r.kv_mb for r in ordered_b]
    coss = [r.query_attn_cosine_sim for r in ordered_b]
    x_labels = [r.short_label for r in ordered_b]

    bar_colors: list[str] = []
    for rec in ordered_b:
        if rec.quant_bits == 16:
            bar_colors.append("#94A3B8" if rec.keep_ratio >= 1.0 else "#64748B")
        elif rec.quant_bits == 4:
            bar_colors.append("#2563EB")
        else:
            bar_colors.append("#0D9488")

    bars = ax_b.bar(
        x_pos,
        kv_mbs,
        width=0.56,
        color=bar_colors,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        alpha=0.92,
        zorder=3,
    )

    max_kv = max(kv_mbs, default=16.0)
    ax_b.set_ylim(0.0, max_kv * 1.56)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(x_labels, fontsize=8.3)
    ax_b.set_ylabel("16-Layer GQA KV Cache Footprint (MiB) ↓", color="#1E293B")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_b.spines["top"].set_visible(False)

    for bar, rec in zip(bars, ordered_b, strict=True):
        is_sweet = rec.keep_ratio == 0.25 and rec.quant_bits == 4
        is_max = rec.keep_ratio == 0.25 and rec.quant_bits == 2
        txt_color = "#1E3A8A" if is_sweet else ("#0F766E" if is_max else "#0F172A")
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            rec.kv_mb + max_kv * 0.025,
            f"{rec.kv_mb:.2f} MiB\n({rec.total_compression_ratio:.1f}×)",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold" if (is_sweet or is_max) else "normal",
            color=txt_color,
            zorder=5,
        )

    # Right axis: Multi-Query Cross-Attention Cosine Fidelity curve
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color("#EA580C")
    ax_b2.spines["right"].set_linewidth(1.1)

    min_cos_b = min(coss, default=0.97)
    # Position the fidelity curve in upper band with generous room below legend and above bars
    y2_lo = min(0.910, max(0.78, min_cos_b - 0.068))
    y2_hi = 1.028
    ax_b2.set_ylim(y2_lo, y2_hi)
    ax_b2.set_yticks([0.92, 0.94, 0.96, 0.98, 1.00])
    ax_b2.set_ylabel("Multi-Query Attention Cosine Similarity ↑", color="#C2410C")
    ax_b2.tick_params(axis="y", colors="#C2410C")

    ax_b2.plot(
        x_pos,
        coss,
        color="#EA580C",
        marker="o",
        linewidth=2.3,
        markersize=7.5,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.9,
        zorder=8,
        label="Attention Cosine Sim",
    )

    for idx, (xv, cv) in enumerate(zip(x_pos, coss, strict=True)):
        if idx == 0:
            dy, ha, dx = 0.0046, "left", 0.06
        elif cv < 0.990:
            dy, ha, dx = -0.0068, "center", 0.0
        else:
            dy, ha, dx = 0.0048, "center", 0.0
        ax_b2.text(
            xv + dx,
            cv + dy,
            f"{cv:.4f}",
            ha=ha,
            va="bottom" if dy > 0 else "top",
            fontsize=7.5,
            fontweight="bold",
            color="#9A3412",
            bbox={
                "boxstyle": "round,pad=0.14",
                "facecolor": "#FFF7ED",
                "edgecolor": "#FDBA74",
                "lw": 0.6,
                "alpha": 0.95,
            },
            zorder=10,
        )

    # Highlight the Pareto sweet-spot operating point in guaranteed open mid-left whitespace
    sweet_idx = next(
        (i for i, r in enumerate(ordered_b) if r.keep_ratio == 0.25 and r.quant_bits == 4),
        None,
    )
    if sweet_idx is not None:
        sr = ordered_b[sweet_idx]
        ax_b.annotate(
            f"Pareto Sweet Spot\n{sr.total_compression_ratio:.1f}× KV · Cos = {sr.query_attn_cosine_sim:.4f}",
            xy=(sweet_idx, sr.kv_mb + max_kv * 0.19),
            xytext=(1.75, max_kv * 0.66),
            fontsize=7.9,
            fontweight="bold",
            color="#1E3A8A",
            bbox={
                "boxstyle": "round,pad=0.32",
                "facecolor": "#EFF6FF",
                "edgecolor": "#2563EB",
                "lw": 1.1,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#2563EB",
                "lw": 1.3,
                "connectionstyle": "arc3,rad=0.14",
            },
            zorder=11,
        )

    vis_n = report.suite_b_meta.get("visual_seq_len", 1024)
    n_layers = report.suite_b_meta.get("num_layers", 16)
    ax_b.set_title(
        f"B. Joint DivMerge × Sink-KIVI Co-Design Frontier (N={vis_n}, {n_layers}-Layer GQA)",
        pad=10,
    )

    legend_handles = [
        mpatches.Patch(color="#94A3B8", label="FP16 KV"),
        mpatches.Patch(color="#2563EB", label="Sink-KIVI 4-bit"),
        mpatches.Patch(color="#0D9488", label="Sink-KIVI 2-bit"),
        plt.Line2D(
            [0],
            [0],
            color="#EA580C",
            marker="o",
            lw=2.2,
            markersize=6.5,
            label="Attention Cos Sim",
        ),
    ]
    ax_b.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=7.9,
        ncol=2,
        framealpha=0.96,
    )

    hw = report.hardware
    cfg = report.config
    fig.suptitle(
        "Antares Lab · Sink-Aware Asymmetric KV-Cache Quantization & DivMerge Co-Design",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.978,
    )
    footer = (
        f"Real Measured Benchmark · {hw.get('device_name')} · PyTorch {hw.get('torch_version')} · "
        f"{hw.get('dtype')} · {n_layers}-Layer GQA (H=16, H_kv=4, D_head=64) · "
        f"Warmup={cfg.get('warmup_runs')}, Timed={cfg.get('timed_runs')} · Seed={cfg.get('seed')}"
    )
    fig.text(0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.5, color="#475569")

    fig.subplots_adjust(left=0.06, right=0.935, top=0.84, bottom=0.145)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
