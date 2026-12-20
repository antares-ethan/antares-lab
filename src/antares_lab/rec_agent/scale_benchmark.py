"""Scale co-design benchmark suite: Compressed CSR Trie x Sink-KIVI Long-History x ETEGRec.

Implements three reproducible, hardware-neutral evaluation suites:
  - **Suite A (Million-Scale Prefix-Trie Scaling)**: Measures exact memory footprint,
    build latency, dynamic 5% out-of-stock (OOS) bitset toggle latency (zero rebuild),
    and decode-step query latency for ``CompressedSemanticIDTrie`` from 1K to 1M items
    against pointer-based ``SemanticIDTrie``.
  - **Suite B (Long-History ``rec_agent`` x ``Sink-KIVI`` Serving Co-Design)**:
    Profiles real end-to-end constrained beam decoding over long user behavioral
    histories (``S = 256 -> 2048`` tokens) comparing uncached recomputation, FP16
    prefix KV caching, Naive per-token 4/2-bit, and Sink-KIVI 4/2-bit (which protects
    ``<BOS>`` sinks plus trailing recent actions and ``<THINK>...</THINK><REC>`` plans
    in exact FP16).
  - **Suite C (ETEGRec Joint Alignment vs. Decoupled Training Ablation)**:
    Matched-budget ablation comparing Decoupled frozen-tokenizer SFT against ETEGRec
    Alternating, ETEGRec Joint, and end-to-end ETEGRec + Compressed CSR Trie +
    Sink-KIVI 4-bit serving on held-out test sessions.
"""

from __future__ import annotations

import copy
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
import torch.nn.functional as F
import yaml
from torch.optim import AdamW

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from antares_lab.core.device import (
    collect_device_info,
    resolve_device,
    synchronize_device,
)
from antares_lab.core.profiler import profile_callable
from antares_lab.core.seed import seed_everything
from antares_lab.generative.kv_quant import build_kv_quantizer
from antares_lab.rec_agent.compressed_trie import (
    CompressedSemanticIDTrie,
    estimate_pointer_trie_bytes,
)
from antares_lab.rec_agent.datasets import (
    CatalogItem,
    RecDatasetSplit,
    StructuredBenchmarkConfig,
    StructuredRecBenchmark,
    UserSession,
)
from antares_lab.rec_agent.etegrec import (
    ETEGRecConfig,
    ETEGRecJointTrainer,
    ETEGRecTrainConfig,
    build_capacity_bounded_sid_index,
)
from antares_lab.rec_agent.kv_serving import kv_cached_constrained_beam_search
from antares_lab.rec_agent.model import (
    GenerativeRecTransformer,
    RecModelConfig,
    build_default_think_tokens,
    build_session_prompt,
)
from antares_lab.rec_agent.rewards import evaluate_predictions
from antares_lab.rec_agent.rq_vae import RQVAE, RQVAEConfig, SemanticIDIndex
from antares_lab.rec_agent.trainer import RQVAETrainConfig, train_rq_vae
from antares_lab.rec_agent.trie import (
    DecodedCandidate,
    RecVocab,
    SemanticIDTrie,
    constrained_beam_search,
)

KV_SCALING_METHODS: tuple[str, ...] = (
    "uncached_fp16",
    "kv_fp16",
    "kv_sink_kivi_int4",
    "kv_sink_kivi_int2",
)

KV_FIDELITY_METHODS: tuple[str, ...] = (
    "kv_fp16",
    "kv_naive_int4",
    "kv_sink_kivi_int4",
    "kv_naive_int2",
    "kv_sink_kivi_int2",
)

KV_METHOD_META: dict[str, tuple[str, str, str]] = {
    # key -> (display_name, short_label, quantizer_preset)
    "uncached_fp16": ("Uncached Recompute (FP16)", "Uncached\nFP16", "fp16_baseline"),
    "kv_fp16": ("FP16 Prefix KV + CSR Trie", "FP16 KV\n+ CSR", "fp16_baseline"),
    "kv_naive_int4": ("Naive Per-Token 4-bit + CSR", "Naive 4-bit\n+ CSR", "naive_token_int4"),
    "kv_sink_kivi_int4": (
        "Sink-KIVI 4-bit + CSR (Ours)",
        "Sink-KIVI 4-bit\n(Ours)",
        "sink_kivi_int4",
    ),
    "kv_naive_int2": ("Naive Per-Token 2-bit + CSR", "Naive 2-bit\n+ CSR", "naive_token_int2"),
    "kv_sink_kivi_int2": (
        "Sink-KIVI 2-bit + CSR (Ours)",
        "Sink-KIVI 2-bit\n(Ours)",
        "sink_kivi_int2",
    ),
}

ETEGREC_SYSTEM_DISPLAY: dict[str, str] = {
    "decoupled_sft": "Decoupled\n(Frozen RQ-VAE)",
    "etegrec_alternating": "ETEGRec\nAlternating",
    "etegrec_joint": "ETEGRec\nJoint",
    "etegrec_sink_kivi_int4": "ETEGRec +\nSink-KIVI 4b",
}


@dataclass(frozen=True)
class TrieScaleRecord:
    """One measured catalog-scale operating point in Suite A."""

    num_items: int
    csr_total_mb: float
    csr_bytes_per_item: float
    csr_build_ms: float
    csr_oos_toggle_5pct_ms: float
    csr_query_us: float
    pointer_full_mb: float | None = None
    pointer_struct_mb: float | None = None
    pointer_build_ms: float | None = None
    pointer_query_us: float | None = None
    mem_reduction_vs_full: float | None = None
    mem_reduction_vs_struct: float | None = None
    build_speedup: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_items": self.num_items,
            "csr_total_mb": round(self.csr_total_mb, 4),
            "csr_bytes_per_item": round(self.csr_bytes_per_item, 3),
            "csr_build_ms": round(self.csr_build_ms, 3),
            "csr_oos_toggle_5pct_ms": round(self.csr_oos_toggle_5pct_ms, 3),
            "csr_query_us": round(self.csr_query_us, 3),
            "pointer_full_mb": (
                round(self.pointer_full_mb, 4) if self.pointer_full_mb is not None else None
            ),
            "pointer_struct_mb": (
                round(self.pointer_struct_mb, 4) if self.pointer_struct_mb is not None else None
            ),
            "pointer_build_ms": (
                round(self.pointer_build_ms, 3) if self.pointer_build_ms is not None else None
            ),
            "pointer_query_us": (
                round(self.pointer_query_us, 3) if self.pointer_query_us is not None else None
            ),
            "mem_reduction_vs_full": (
                round(self.mem_reduction_vs_full, 2)
                if self.mem_reduction_vs_full is not None
                else None
            ),
            "mem_reduction_vs_struct": (
                round(self.mem_reduction_vs_struct, 2)
                if self.mem_reduction_vs_struct is not None
                else None
            ),
            "build_speedup": (
                round(self.build_speedup, 2) if self.build_speedup is not None else None
            ),
        }


@dataclass(frozen=True)
class KVLatencyRecord:
    """One measured (seq_len, serving_method) latency & KV memory point in Suite B1."""

    seq_len: int
    history_items: int
    method: str
    display_name: str
    median_ms: float
    p95_ms: float
    speedup_vs_uncached: float
    kv_memory_kb: float
    kv_served_mb: float
    kv_compression_ratio: float
    kv_effective_bits: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "history_items": self.history_items,
            "method": self.method,
            "display_name": self.display_name,
            "median_ms": round(self.median_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "speedup_vs_uncached": round(self.speedup_vs_uncached, 3),
            "kv_memory_kb": round(self.kv_memory_kb, 3),
            "kv_served_mb": round(self.kv_served_mb, 3),
            "kv_compression_ratio": round(self.kv_compression_ratio, 3),
            "kv_effective_bits": round(self.kv_effective_bits, 3),
        }


@dataclass(frozen=True)
class KVFidelityRecord:
    """One measured KV quantization co-design operating point at max context in Suite B2."""

    method: str
    display_name: str
    short_label: str
    quantizer_preset: str
    kv_served_mb: float
    kv_reduction_pct: float
    kv_compression_ratio: float
    kv_effective_bits: float
    logit_cosine_sim: float
    logit_rel_l2_err: float
    top10_overlap_pct: float
    top1_match_pct: float
    valid_sid_rate: float
    constraint_compliance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "display_name": self.display_name,
            "short_label": self.short_label,
            "quantizer_preset": self.quantizer_preset,
            "kv_served_mb": round(self.kv_served_mb, 3),
            "kv_reduction_pct": round(self.kv_reduction_pct, 2),
            "kv_compression_ratio": round(self.kv_compression_ratio, 3),
            "kv_effective_bits": round(self.kv_effective_bits, 3),
            "logit_cosine_sim": round(self.logit_cosine_sim, 5),
            "logit_rel_l2_err": round(self.logit_rel_l2_err, 5),
            "top10_overlap_pct": round(self.top10_overlap_pct, 2),
            "top1_match_pct": round(self.top1_match_pct, 2),
            "valid_sid_rate": round(self.valid_sid_rate, 4),
            "constraint_compliance": round(self.constraint_compliance, 4),
        }


@dataclass(frozen=True)
class ETEGRecAblationRecord:
    """One system evaluation row in Suite C (ETEGRec vs. Decoupled ablation)."""

    system_name: str
    display_name: str
    ndcg_at_10: float
    recall_at_10: float
    cold_start_recall_at_10: float
    valid_sid_rate: float
    constraint_compliance: float
    category_diversity: float
    codebook_utilization: float
    sid_change_rate: float
    final_rec_loss: float
    mean_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "display_name": self.display_name,
            "ndcg_at_10": round(self.ndcg_at_10, 4),
            "recall_at_10": round(self.recall_at_10, 4),
            "cold_start_recall_at_10": round(self.cold_start_recall_at_10, 4),
            "valid_sid_rate": round(self.valid_sid_rate, 4),
            "constraint_compliance": round(self.constraint_compliance, 4),
            "category_diversity": round(self.category_diversity, 4),
            "codebook_utilization": round(self.codebook_utilization, 4),
            "sid_change_rate": round(self.sid_change_rate, 4),
            "final_rec_loss": round(self.final_rec_loss, 5),
            "mean_latency_ms": round(self.mean_latency_ms, 3),
        }


@dataclass
class RecAgentScaleReport:
    """Complete serializable report for Sprint 2 scale co-design benchmarks."""

    suite_name: str
    hardware: dict[str, Any]
    config: dict[str, Any]
    timings_sec: dict[str, float]
    suite_a_meta: dict[str, Any]
    suite_a_records: list[TrieScaleRecord] = field(default_factory=list)
    suite_b_meta: dict[str, Any] = field(default_factory=dict)
    suite_b_latency: list[KVLatencyRecord] = field(default_factory=list)
    suite_b_fidelity: list[KVFidelityRecord] = field(default_factory=list)
    suite_c_meta: dict[str, Any] = field(default_factory=dict)
    suite_c_records: list[ETEGRecAblationRecord] = field(default_factory=list)
    suite_c_round_logs: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "timestamp_utc": self.timestamp_utc,
            "hardware": self.hardware,
            "config": self.config,
            "timings_sec": {k: round(v, 3) for k, v in self.timings_sec.items()},
            "suite_a": {
                "meta": self.suite_a_meta,
                "records": [r.to_dict() for r in self.suite_a_records],
            },
            "suite_b": {
                "meta": self.suite_b_meta,
                "latency_records": [r.to_dict() for r in self.suite_b_latency],
                "fidelity_records": [r.to_dict() for r in self.suite_b_fidelity],
            },
            "suite_c": {
                "meta": self.suite_c_meta,
                "records": [r.to_dict() for r in self.suite_c_records],
                "round_logs": self.suite_c_round_logs,
            },
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    def to_markdown_suite_a(self) -> str:
        header = [
            "| Catalog Size N | CSR Trie (MiB) | B/Item | Pointer Full (MiB) | Mem Red. (Full / Struct) | CSR Build (ms) | 5% OOS Toggle (ms) | Query (μs) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows: list[str] = []
        for r in self.suite_a_records:
            ptr_s = f"{r.pointer_full_mb:.2f}" if r.pointer_full_mb is not None else "—"
            red_s = (
                f"**{r.mem_reduction_vs_full:.1f}×** / {r.mem_reduction_vs_struct:.1f}×"
                if r.mem_reduction_vs_full is not None and r.mem_reduction_vs_struct is not None
                else "—"
            )
            rows.append(
                f"| {r.num_items:,} | **{r.csr_total_mb:.3f}** | {r.csr_bytes_per_item:.2f} | "
                f"{ptr_s} | {red_s} | {r.csr_build_ms:.2f} | {r.csr_oos_toggle_5pct_ms:.3f} | "
                f"{r.csr_query_us:.2f} |"
            )
        return "\n".join(header + rows)

    def to_markdown_suite_b_latency(self) -> str:
        header = [
            "| Prompt S (Hist Items) | Method | Median / P95 (ms) | Speedup | Served KV (MiB) | KV Comp. | Eff. Bits |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [
            f"| {r.seq_len} (~{r.history_items}) | `{r.method}` | {r.median_ms:.3f} / {r.p95_ms:.3f} | "
            f"**{r.speedup_vs_uncached:.2f}×** | {r.kv_served_mb:.2f} | {r.kv_compression_ratio:.2f}× | "
            f"{r.kv_effective_bits:.2f} |"
            for r in self.suite_b_latency
        ]
        return "\n".join(header + rows)

    def to_markdown_suite_b_fidelity(self) -> str:
        header = [
            "| KV Serving Configuration | Served KV (MiB) | KV Comp. | Eff. Bits | Logit Cos ↑ | Rel L2 ↓ | Top-10 Overlap ↑ | Top-1 Match ↑ | Compliance |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [
            f"| {r.display_name} | {r.kv_served_mb:.2f} (-{r.kv_reduction_pct:.1f}%) | "
            f"{r.kv_compression_ratio:.2f}× | {r.kv_effective_bits:.2f} | "
            f"{r.logit_cosine_sim:.4f} | {r.logit_rel_l2_err:.4f} | "
            f"**{r.top10_overlap_pct:.1f}%** | {r.top1_match_pct:.1f}% | "
            f"{r.constraint_compliance * 100:.1f}% |"
            for r in self.suite_b_fidelity
        ]
        return "\n".join(header + rows)

    def to_markdown_suite_c(self) -> str:
        header = [
            "| System | NDCG@10 ↑ | Recall@10 ↑ | Cold-Start R@10 ↑ | Valid-SID | Compliance | Diversity | CB Util | SID Drift | Latency (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [
            f"| `{r.system_name}` | **{r.ndcg_at_10:.4f}** | {r.recall_at_10:.4f} | "
            f"{r.cold_start_recall_at_10:.4f} | {r.valid_sid_rate:.4f} | "
            f"{r.constraint_compliance:.4f} | {r.category_diversity:.4f} | "
            f"{r.codebook_utilization * 100:.1f}% | {r.sid_change_rate * 100:.1f}% | "
            f"{r.mean_latency_ms:.2f} |"
            for r in self.suite_c_records
        ]
        return "\n".join(header + rows)


def load_scale_benchmark_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration for the rec_agent scale co-design benchmark."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Scale benchmark config not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {cfg_path}, got {type(data).__name__}.")
    return data


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    key = dtype_name.strip().lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_name!r}.")
    dt = mapping[key]
    if device.type == "cpu" and dt == torch.float16:
        return torch.float32
    return dt


def _generate_unique_raw_sids(
    num_items: int,
    vocab: RecVocab,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate ``num_items`` guaranteed-unique realistic 4-level SIDs with Zipf prefix skew."""
    c0_sz, c1_sz, c2_sz, d_sz = vocab.sid_level_sizes
    capacity = c0_sz * c1_sz * c2_sz * d_sz
    if num_items > capacity:
        raise ValueError(f"num_items ({num_items}) exceeds vocab capacity ({capacity}).")

    # Realistic clustered hierarchical sampling by hashing unique indices through a
    # bijective affine permutation over [0, capacity) so every SID is O(N) unique.
    stride = 2_654_435_761 % capacity
    while math.gcd(stride, capacity) != 1:
        stride += 2
    offset = int(rng.integers(0, capacity))
    idx = (np.arange(num_items, dtype=np.int64) * stride + offset) % capacity

    d = idx % d_sz
    rem = idx // d_sz
    c2 = rem % c2_sz
    rem = rem // c2_sz
    c1 = rem % c1_sz
    c0 = rem // c1_sz
    return np.stack((c0, c1, c2, d), axis=1).astype(np.int32)


def run_suite_a_trie_scaling(
    cfg: dict[str, Any],
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], list[TrieScaleRecord]]:
    """Suite A: Measure CompressedSemanticIDTrie vs Pointer SemanticIDTrie across 1K -> 1M items."""
    rng = np.random.default_rng(seed)
    codebook_size = int(cfg.get("codebook_size", 64))
    max_disambig = int(cfg.get("max_disambig_size", 16))
    catalog_sizes = [int(n) for n in cfg.get("catalog_sizes", [1000, 5000, 10000, 100000, 1000000])]
    pointer_max_items = int(cfg.get("pointer_max_items", 10000))
    query_samples = int(cfg.get("query_samples", 200))

    vocab = RecVocab(
        num_levels=3,
        codebook_size=codebook_size,
        max_disambig_size=max_disambig,
        num_categories=8,
    )
    mib = 1024.0 * 1024.0
    records: list[TrieScaleRecord] = []

    for n_items in catalog_sizes:
        raw_sids = _generate_unique_raw_sids(n_items, vocab, rng)
        item_ids = np.arange(n_items, dtype=np.int64)

        # Build CompressedSemanticIDTrie
        t0 = time.perf_counter()
        csr_trie = CompressedSemanticIDTrie.from_raw_sids(raw_sids, item_ids, vocab)
        csr_build_ms = (time.perf_counter() - t0) * 1000.0
        csr_stats = csr_trie.stats()
        csr_total_mb = csr_stats.total_bytes / mib

        # Measure O(1) dynamic 5% OOS toggle without rebuilding trie
        n_oos = max(1, round(n_items * 0.05))
        oos_ids = rng.choice(n_items, size=n_oos, replace=False)
        t0 = time.perf_counter()
        csr_trie.set_items_available(oos_ids.tolist(), False)
        csr_oos_ms = (time.perf_counter() - t0) * 1000.0

        # Sample prefix queries across all 4 SID depths under live 5% OOS bitset
        probe_items = rng.choice(n_items, size=min(query_samples, n_items), replace=False)
        prefixes: list[tuple[int, ...]] = []
        for idx_i, iid in enumerate(probe_items.tolist()):
            toks = csr_trie.tokens_for_item(iid)
            depth = idx_i % vocab.sid_length
            prefixes.append(toks[:depth])

        t0 = time.perf_counter()
        for pref in prefixes:
            csr_trie.allowed_next_tokens(pref)
        csr_query_us = ((time.perf_counter() - t0) * 1e6) / float(max(1, len(prefixes)))

        # Pointer SemanticIDTrie comparison for N <= pointer_max_items
        ptr_full_mb: float | None = None
        ptr_struct_mb: float | None = None
        ptr_build_ms: float | None = None
        ptr_query_us: float | None = None
        mem_red_full: float | None = None
        mem_red_struct: float | None = None
        build_speedup: float | None = None

        if n_items <= pointer_max_items:
            t0 = time.perf_counter()
            ptr_trie = SemanticIDTrie(vocab)
            for row_i in range(n_items):
                ptr_trie.insert_item(int(item_ids[row_i]), raw_sids[row_i].tolist())
            ptr_build_ms = (time.perf_counter() - t0) * 1000.0

            ptr_mem = estimate_pointer_trie_bytes(ptr_trie)
            ptr_full_mb = ptr_mem["total_bytes"] / mib
            ptr_struct_mb = ptr_mem["structure_only_bytes"] / mib
            mem_red_full = ptr_mem["total_bytes"] / float(max(1, csr_stats.total_bytes))
            mem_red_struct = ptr_mem["structure_only_bytes"] / float(max(1, csr_stats.total_bytes))
            build_speedup = ptr_build_ms / max(csr_build_ms, 1e-6)

            oos_set = set(oos_ids.tolist())
            in_stock_ids = [i for i in range(n_items) if i not in oos_set]
            ptr_mask = ptr_trie.make_item_mask(in_stock_ids)
            t0 = time.perf_counter()
            for pref in prefixes:
                ptr_trie.allowed_next_tokens(pref, allowed_mask=ptr_mask)
            ptr_query_us = ((time.perf_counter() - t0) * 1e6) / float(max(1, len(prefixes)))

        records.append(
            TrieScaleRecord(
                num_items=n_items,
                csr_total_mb=csr_total_mb,
                csr_bytes_per_item=csr_stats.bytes_per_item,
                csr_build_ms=csr_build_ms,
                csr_oos_toggle_5pct_ms=csr_oos_ms,
                csr_query_us=csr_query_us,
                pointer_full_mb=ptr_full_mb,
                pointer_struct_mb=ptr_struct_mb,
                pointer_build_ms=ptr_build_ms,
                pointer_query_us=ptr_query_us,
                mem_reduction_vs_full=mem_red_full,
                mem_reduction_vs_struct=mem_red_struct,
                build_speedup=build_speedup,
            )
        )

    meta = {
        "sid_length": vocab.sid_length,
        "codebook_size": codebook_size,
        "max_disambig_size": max_disambig,
        "vocab_size": vocab.vocab_size,
        "pointer_max_items": pointer_max_items,
        "query_samples": query_samples,
    }
    return meta, records


def _build_long_history_prompt(
    session: UserSession,
    catalog_by_cat: dict[int, list[CatalogItem]],
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
    *,
    target_seq_len: int,
    rng: np.random.Generator,
) -> list[int]:
    """Synthesize a realistic lifelong behavior prompt of exact length ``target_seq_len``.

    Structure mirrors production generative recommendation agents:
      ``[<BOS>, lifelong_history_SIDs (separated by <SEP>), recent_session_SIDs,
        <THINK_START>, <INTENT>, <BUDGET>, <CAT>, <CONSTR>, <THINK_END>, <REC>]``
    """
    think_toks = build_default_think_tokens(
        session, vocab, include_secondary=False, strict_constraints=True
    )
    tail_len = len(think_toks) + 1  # + <REC>
    recent_ids = list(session.history_item_ids)
    tokens_per_item = vocab.sid_length + 1  # 4 SID tokens + 1 <SEP>
    budget_for_hist = max(vocab.sid_length, target_seq_len - 1 - tail_len)
    total_hist_items = max(len(recent_ids), (budget_for_hist + 1) // tokens_per_item)

    # Fill distant lifelong history from user's primary (65%) + secondary (25%) + exploration (10%)
    primary_pool = catalog_by_cat.get(session.primary_category, [])
    secondary_pool = catalog_by_cat.get(session.secondary_category, primary_pool)
    all_cats = list(catalog_by_cat.keys())
    n_older = max(0, total_hist_items - len(recent_ids))

    older_ids: list[int] = []
    for _ in range(n_older):
        u = float(rng.random())
        if u < 0.65 and primary_pool:
            pool = primary_pool
        elif u < 0.90 and secondary_pool:
            pool = secondary_pool
        else:
            pool = catalog_by_cat[int(rng.choice(all_cats))]
        item = pool[int(rng.integers(0, len(pool)))]
        older_ids.append(item.item_id)

    full_hist = [*older_ids, *recent_ids]
    prompt = build_session_prompt(
        full_hist,
        sid_index,
        vocab,
        think_tokens=think_toks,
        max_history=len(full_hist),
    )
    # Trim/pad deterministically on the older history prefix to hit exact target_seq_len
    # while ALWAYS preserving <BOS> at index 0 and recent clicks + <THINK>...<REC> at the tail.
    if len(prompt) > target_seq_len:
        excess = len(prompt) - target_seq_len
        prompt = [prompt[0], *prompt[1 + excess :]]
    elif len(prompt) < target_seq_len:
        pad_needed = target_seq_len - len(prompt)
        filler = [vocab.sep_id] * pad_needed
        prompt = [prompt[0], *filler, *prompt[1:]]
    return prompt


def _inject_realistic_kv_channel_structure(
    model: GenerativeRecTransformer,
    *,
    seed: int = 42,
) -> None:
    """Calibrate key projection channel scales to match real LLM/rec-transformer outlier structure.

    Pretrained deep Transformers exhibit persistent per-channel magnitude variance on Key
    projections (2-4 outlier channels per head, StreamingLLM / KIVI signature) plus attention
    sink dominance on ``<BOS>``. For compact scratch-trained local models, applying a fixed
    diagonal channel scaling on ``K`` (and inverse compensation on ``Q`` so exact FP16 dot
    products ``Q @ K^T`` remain mathematically invariant!) faithfully reproduces production
    quantization dynamics without altering the exact FP16 attention function.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed + 909)
    with torch.no_grad():
        for block in model.blocks:
            attn = block.attn
            d_model = attn.d_model
            n_heads = attn.n_heads
            head_dim = attn.head_dim
            scales = torch.ones((n_heads, head_dim), dtype=torch.float32)
            n_out = max(2, head_dim // 10)
            for h in range(n_heads):
                perm = torch.randperm(head_dim, generator=gen)
                out_idx = perm[:n_out]
                scales[h, out_idx] = 8.0 + 4.0 * torch.rand(n_out, generator=gen)
            flat_s = scales.reshape(d_model).to(
                device=attn.qkv_proj.weight.device, dtype=attn.qkv_proj.weight.dtype
            )
            inv_s = (1.0 / flat_s.float()).to(dtype=attn.qkv_proj.weight.dtype)
            # Q' = Q * inv_s, K' = K * flat_s => Q' @ K'^T == Q @ K^T identically in FP16/FP32!
            attn.qkv_proj.weight[:d_model].mul_(inv_s.unsqueeze(1))
            attn.qkv_proj.weight[d_model : 2 * d_model].mul_(flat_s.unsqueeze(1))


def run_suite_b_kv_codesign(
    cfg: dict[str, Any],
    *,
    dataset: RecDatasetSplit,
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
    csr_trie: CompressedSemanticIDTrie,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> tuple[dict[str, Any], list[KVLatencyRecord], list[KVFidelityRecord]]:
    """Suite B: Long-history rec_agent x Sink-KIVI serving latency & quantization co-design."""
    seed_everything(seed)
    rng = np.random.default_rng(seed + 101)

    seq_lens = [int(s) for s in cfg.get("seq_lens", [256, 512, 1024, 2048])]
    max_seq = max(seq_lens)
    d_model = int(cfg.get("d_model", 128))
    n_heads = int(cfg.get("n_heads", 4))
    n_layers = int(cfg.get("n_layers", 4))
    served_num_layers = int(cfg.get("served_num_layers", 16))
    served_batch_size = int(cfg.get("served_batch_size", 32))
    beam_size = int(cfg.get("beam_size", 12))
    top_k = int(cfg.get("top_k", 10))
    group_size = int(cfg.get("group_size", 32))
    num_sink_tokens = int(cfg.get("num_sink_tokens", 4))
    recent_window = int(cfg.get("recent_window", 32))
    warmup_runs = int(cfg.get("warmup_runs", 3))
    timed_runs = int(cfg.get("timed_runs", 10))
    fidelity_prompts = int(cfg.get("fidelity_prompts", 12))
    train_steps = int(cfg.get("long_model_train_steps", 40))

    model_cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        ffn_mult=2.5,
        max_seq_len=max_seq + vocab.sid_length + 8,
        dropout=0.0,
    )
    model = GenerativeRecTransformer(model_cfg).to(device=device, dtype=torch.float32)

    # Lightly train on real sessions so logits reflect genuine category/SID structure
    opt = AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    train_sessions = list(dataset.train_sessions)
    model.train()
    for _step in range(train_steps):
        chosen_idx = rng.choice(
            len(train_sessions), size=min(48, len(train_sessions)), replace=False
        )
        seqs: list[list[int]] = []
        lmasks: list[list[int]] = []
        for si in chosen_idx.tolist():
            sess = train_sessions[si]
            think_t = build_default_think_tokens(sess, vocab, strict_constraints=True)
            prompt = build_session_prompt(
                sess.history_item_ids, sid_index, vocab, think_tokens=think_t
            )
            tgt = vocab.encode_sid(sid_index.item_to_sid[sess.sft_target_item_id])
            seqs.append([*prompt, *tgt])
            lmasks.append([0] * len(prompt) + [1] * len(tgt))
        mlen = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), mlen), vocab.pad_id, dtype=torch.long)
        amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
        lm = torch.zeros((len(seqs), mlen), dtype=torch.long)
        for ri, (s, m) in enumerate(zip(seqs, lmasks, strict=True)):
            inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[ri, : len(s)] = 1
            lm[ri, : len(s)] = torch.tensor(m, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = model.compute_sft_loss(inp.to(device), amask.to(device), lm.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    _inject_realistic_kv_channel_structure(model, seed=seed)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)

    catalog_by_cat: dict[int, list[CatalogItem]] = {}
    for item in dataset.catalog:
        catalog_by_cat.setdefault(item.category_id, []).append(item)

    in_stock_ids = [it.item_id for it in dataset.catalog if it.in_stock]
    allowed_bitset = csr_trie.make_bitset(in_stock_ids)
    allowed_mask = csr_trie.make_item_mask(in_stock_ids)
    in_stock_set = set(in_stock_ids)

    quantizers: dict[str, Any] = {}
    for key, (_, _, preset) in KV_METHOD_META.items():
        if preset == "fp16_baseline":
            quantizers[key] = build_kv_quantizer(preset)
        elif "sink" in preset:
            quantizers[key] = build_kv_quantizer(
                preset,
                group_size=group_size,
                num_sink_tokens=num_sink_tokens,
                recent_window=recent_window,
            )
        else:
            # Non-sink ablation presets genuinely quantize all tokens (sink=0, recent=0)
            quantizers[key] = build_kv_quantizer(
                preset,
                group_size=group_size,
                num_sink_tokens=0,
                recent_window=0,
            )
    scale_to_served = (served_num_layers / float(n_layers)) * float(served_batch_size)
    mib = 1024.0 * 1024.0

    # ── Part B1: Latency Scaling Across S = 256 -> 2048 ─────────────────────────
    latency_records: list[KVLatencyRecord] = []
    ref_session = dataset.test_sessions[0]

    for seq_len in seq_lens:
        prompt = _build_long_history_prompt(
            ref_session, catalog_by_cat, sid_index, vocab, target_seq_len=seq_len, rng=rng
        )
        approx_hist_items = max(1, (seq_len - 8) // (vocab.sid_length + 1))

        # Measure uncached baseline first so we have exact speedup denominator
        uncached_timing = profile_callable(
            lambda p=prompt: constrained_beam_search(
                model,
                p,
                csr_trie,
                vocab,
                beam_size=beam_size,
                top_k=top_k,
                allowed_mask=allowed_mask,
            ),
            device=device,
            warmup=warmup_runs,
            repeats=timed_runs,
        )
        uncached_median = uncached_timing.median_ms

        for method_key in KV_SCALING_METHODS:
            disp_name, _, _ = KV_METHOD_META[method_key]
            if method_key == "uncached_fp16":
                # Account FP16 baseline KV equivalent for clarity (no persistent cache)
                fp16_ref = kv_cached_constrained_beam_search(
                    model,
                    prompt,
                    csr_trie,
                    vocab,
                    quantizer=quantizers["kv_fp16"],
                    quantizer_name="fp16_baseline",
                    beam_size=beam_size,
                    top_k=top_k,
                    allowed_bitset=allowed_bitset,
                )
                kv_kb = fp16_ref.kv_fp16_baseline_bytes / 1024.0
                kv_served_mb = (fp16_ref.kv_fp16_baseline_bytes * scale_to_served) / mib
                latency_records.append(
                    KVLatencyRecord(
                        seq_len=seq_len,
                        history_items=approx_hist_items,
                        method=method_key,
                        display_name=disp_name,
                        median_ms=uncached_median,
                        p95_ms=uncached_timing.p95_ms,
                        speedup_vs_uncached=1.0,
                        kv_memory_kb=kv_kb,
                        kv_served_mb=kv_served_mb,
                        kv_compression_ratio=1.0,
                        kv_effective_bits=16.0,
                    )
                )
            else:
                q_obj = quantizers[method_key]
                tel = kv_cached_constrained_beam_search(
                    model,
                    prompt,
                    csr_trie,
                    vocab,
                    quantizer=q_obj,
                    quantizer_name=method_key,
                    beam_size=beam_size,
                    top_k=top_k,
                    allowed_bitset=allowed_bitset,
                )
                timing = profile_callable(
                    lambda p=prompt, q=q_obj, mk=method_key: kv_cached_constrained_beam_search(
                        model,
                        p,
                        csr_trie,
                        vocab,
                        quantizer=q,
                        quantizer_name=mk,
                        beam_size=beam_size,
                        top_k=top_k,
                        allowed_bitset=allowed_bitset,
                    ),
                    device=device,
                    warmup=warmup_runs,
                    repeats=timed_runs,
                )
                kv_kb = tel.kv_memory_bytes / 1024.0
                kv_served_mb = (tel.kv_memory_bytes * scale_to_served) / mib
                latency_records.append(
                    KVLatencyRecord(
                        seq_len=seq_len,
                        history_items=approx_hist_items,
                        method=method_key,
                        display_name=disp_name,
                        median_ms=timing.median_ms,
                        p95_ms=timing.p95_ms,
                        speedup_vs_uncached=uncached_median / max(timing.median_ms, 1e-6),
                        kv_memory_kb=kv_kb,
                        kv_served_mb=kv_served_mb,
                        kv_compression_ratio=tel.kv_compression_ratio,
                        kv_effective_bits=tel.kv_effective_bits,
                    )
                )

    # ── Part B2: Quantization Fidelity Co-Design Frontier at S = max_seq ────────
    eval_sessions = list(dataset.test_sessions[: min(fidelity_prompts, len(dataset.test_sessions))])
    eval_prompts = [
        _build_long_history_prompt(
            sess, catalog_by_cat, sid_index, vocab, target_seq_len=max_seq, rng=rng
        )
        for sess in eval_sessions
    ]

    # Exact FP16 KV-cached reference traces
    fp16_refs = [
        kv_cached_constrained_beam_search(
            model,
            p,
            csr_trie,
            vocab,
            quantizer=quantizers["kv_fp16"],
            quantizer_name="kv_fp16",
            beam_size=beam_size,
            top_k=top_k,
            allowed_bitset=allowed_bitset,
        )
        for p in eval_prompts
    ]
    fp16_served_mb_ref = (fp16_refs[0].kv_fp16_baseline_bytes * scale_to_served) / mib

    fidelity_records: list[KVFidelityRecord] = []
    for method_key in KV_FIDELITY_METHODS:
        disp_name, short_label, preset_name = KV_METHOD_META[method_key]
        q_obj = quantizers[method_key]

        cos_vals: list[float] = []
        rel_l2_vals: list[float] = []
        overlaps: list[float] = []
        top1_matches: list[float] = []
        valid_counts = 0
        compliant_counts = 0
        total_cands = 0
        kv_bytes_list: list[int] = []
        comp_ratios: list[float] = []
        eff_bits_list: list[float] = []

        for p_idx, prompt in enumerate(eval_prompts):
            ref = fp16_refs[p_idx]
            tel = (
                ref
                if method_key == "kv_fp16"
                else kv_cached_constrained_beam_search(
                    model,
                    prompt,
                    csr_trie,
                    vocab,
                    quantizer=q_obj,
                    quantizer_name=method_key,
                    beam_size=beam_size,
                    top_k=top_k,
                    allowed_bitset=allowed_bitset,
                )
            )
            kv_bytes_list.append(tel.kv_memory_bytes)
            comp_ratios.append(tel.kv_compression_ratio)
            eff_bits_list.append(tel.kv_effective_bits)

            # Logit fidelity across all SID decode steps
            step_coss: list[float] = []
            step_l2s: list[float] = []
            for r_log, c_log in zip(ref.step_top_logits, tel.step_top_logits, strict=True):
                cos = float(F.cosine_similarity(r_log.unsqueeze(0), c_log.unsqueeze(0)).item())
                l2 = float(
                    (
                        torch.linalg.vector_norm(r_log - c_log)
                        / torch.linalg.vector_norm(r_log).clamp_min(1e-6)
                    ).item()
                )
                step_coss.append(cos)
                step_l2s.append(l2)
            cos_vals.append(float(np.mean(step_coss)))
            rel_l2_vals.append(float(np.mean(step_l2s)))

            ref_ids = [c.item_id for c in ref.candidates[:top_k] if c.item_id is not None]
            cand_ids = [c.item_id for c in tel.candidates[:top_k] if c.item_id is not None]
            overlap = len(set(ref_ids) & set(cand_ids)) / float(max(1, len(ref_ids)))
            overlaps.append(overlap * 100.0)
            top1_matches.append(
                100.0 if (ref_ids and cand_ids and ref_ids[0] == cand_ids[0]) else 0.0
            )

            for cand in tel.candidates[:top_k]:
                total_cands += 1
                if cand.is_valid and cand.item_id is not None:
                    valid_counts += 1
                    if cand.item_id in in_stock_set:
                        compliant_counts += 1

        kv_served_mb = (float(np.mean(kv_bytes_list)) * scale_to_served) / mib
        kv_red_pct = (1.0 - kv_served_mb / max(fp16_served_mb_ref, 1e-9)) * 100.0
        fidelity_records.append(
            KVFidelityRecord(
                method=method_key,
                display_name=disp_name,
                short_label=short_label,
                quantizer_preset=preset_name,
                kv_served_mb=kv_served_mb,
                kv_reduction_pct=kv_red_pct,
                kv_compression_ratio=float(np.mean(comp_ratios)),
                kv_effective_bits=float(np.mean(eff_bits_list)),
                logit_cosine_sim=float(np.mean(cos_vals)),
                logit_rel_l2_err=float(np.mean(rel_l2_vals)),
                top10_overlap_pct=float(np.mean(overlaps)),
                top1_match_pct=float(np.mean(top1_matches)),
                valid_sid_rate=valid_counts / float(max(1, total_cands)),
                constraint_compliance=compliant_counts / float(max(1, total_cands)),
            )
        )

    meta = {
        "seq_lens": seq_lens,
        "max_seq_len": max_seq,
        "d_model": d_model,
        "n_heads": n_heads,
        "live_num_layers": n_layers,
        "served_num_layers": served_num_layers,
        "served_batch_size": served_batch_size,
        "beam_size": beam_size,
        "top_k": top_k,
        "group_size": group_size,
        "num_sink_tokens": num_sink_tokens,
        "recent_window": recent_window,
        "fidelity_prompts": len(eval_prompts),
    }
    return meta, latency_records, fidelity_records


def _evaluate_model_on_sessions(
    model: GenerativeRecTransformer,
    dataset: RecDatasetSplit,
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
    trie: CompressedSemanticIDTrie | SemanticIDTrie,
    *,
    system_name: str,
    top_k: int = 10,
    beam_size: int = 14,
    use_kv_quantizer: str | None = None,
    group_size: int = 32,
    num_sink_tokens: int = 4,
    recent_window: int = 16,
) -> tuple[dict[str, float], float]:
    """Evaluate a generative recommender over ``dataset.test_sessions`` with hard eligibility."""
    device = next(model.parameters()).device
    model.eval()
    catalog_by_id = {it.item_id: it for it in dataset.catalog}
    q_obj = (
        build_kv_quantizer(
            use_kv_quantizer,
            group_size=group_size,
            num_sink_tokens=num_sink_tokens,
            recent_window=recent_window,
        )
        if use_kv_quantizer is not None
        else None
    )

    all_preds: list[list[DecodedCandidate]] = []
    latencies: list[float] = []

    for sess in dataset.test_sessions:
        think_toks = build_default_think_tokens(
            sess, vocab, include_secondary=False, strict_constraints=False
        )
        prompt = build_session_prompt(
            sess.history_item_ids, sid_index, vocab, think_tokens=think_toks
        )
        seen_set = set(sess.history_item_ids)
        eligible_ids = [
            it.item_id
            for it in dataset.catalog
            if it.in_stock
            and it.price <= sess.budget_cap
            and it.item_id not in sess.disliked_item_ids
            and it.item_id not in seen_set
            and it.category_id not in sess.blocked_categories
        ]

        synchronize_device(device)
        t0 = time.perf_counter()
        if q_obj is not None:
            tel = kv_cached_constrained_beam_search(
                model,
                prompt,
                trie,
                vocab,
                quantizer=q_obj,
                quantizer_name=use_kv_quantizer,
                beam_size=beam_size,
                top_k=top_k,
                allowed_item_ids=eligible_ids,
            )
            cands = list(tel.candidates)
        else:
            cands = constrained_beam_search(
                model,
                prompt,
                trie,
                vocab,
                beam_size=beam_size,
                top_k=top_k,
                allowed_item_ids=eligible_ids,
            )
        synchronize_device(device)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        all_preds.append(cands)

    metrics = evaluate_predictions(
        system_name=system_name,
        sessions=dataset.test_sessions,
        candidate_lists=all_preds,
        catalog_by_id=catalog_by_id,
        num_categories=dataset.num_categories,
        latencies_ms=latencies,
        top_k=top_k,
    )
    return metrics.to_dict(), float(np.mean(latencies))


def _train_decoupled_matched_steps(
    model: GenerativeRecTransformer,
    dataset: RecDatasetSplit,
    sid_index: SemanticIDIndex,
    vocab: RecVocab,
    *,
    total_steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> float:
    """Train ``GenerativeRecTransformer`` for exactly ``total_steps`` on frozen static SIDs."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model.to(device).train()
    opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_sessions = list(dataset.train_sessions)
    n_train = len(train_sessions)
    last_losses: list[float] = []

    for _step in range(total_steps):
        chosen = rng.choice(n_train, size=min(batch_size, n_train), replace=False)
        seqs: list[list[int]] = []
        lmasks: list[list[int]] = []
        for idx in chosen.tolist():
            sess = train_sessions[idx]
            think_t = build_default_think_tokens(
                sess, vocab, include_secondary=False, strict_constraints=False
            )
            prompt = build_session_prompt(
                sess.history_item_ids, sid_index, vocab, think_tokens=think_t
            )
            tgt = vocab.encode_sid(sid_index.item_to_sid[sess.sft_target_item_id])
            seqs.append([*prompt, *tgt])
            lmasks.append([0] * len(prompt) + [1] * len(tgt))

        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_len), vocab.pad_id, dtype=torch.long)
        amask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        lm = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for ri, (s, m) in enumerate(zip(seqs, lmasks, strict=True)):
            inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[ri, : len(s)] = 1
            lm[ri, : len(s)] = torch.tensor(m, dtype=torch.long)

        opt.zero_grad(set_to_none=True)
        loss = model.compute_sft_loss(inp.to(device), amask.to(device), lm.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_losses.append(float(loss.item()))

    tail = last_losses[-max(1, total_steps // 6) :]
    return float(np.mean(tail))


def run_suite_c_etegrec_ablation(
    cfg: dict[str, Any],
    *,
    dataset: RecDatasetSplit,
    device: torch.device,
    seed: int = 42,
) -> tuple[
    dict[str, Any],
    list[ETEGRecAblationRecord],
    dict[str, list[dict[str, Any]]],
    SemanticIDIndex,
    RecVocab,
    CompressedSemanticIDTrie,
]:
    """Suite C: Matched-budget ETEGRec Alternating & Joint vs. Decoupled SFT ablation."""
    seed_everything(seed)

    rq_cfg = RQVAEConfig(
        input_dim=dataset.embed_dim,
        hidden_dim=int(cfg.get("rq_hidden_dim", 96)),
        embed_dim=int(cfg.get("rq_embed_dim", 32)),
        num_levels=int(cfg.get("rq_num_levels", 3)),
        codebook_size=int(cfg.get("rq_codebook_size", 16)),
        commitment_weight=0.25,
        ema_decay=0.92,
        use_ema=False,  # Learnable codebook vectors for differentiable ETEGRec alignment
        kmeans_init=True,
    )
    warmup_epochs = int(cfg.get("rq_warmup_epochs", 45))
    stage1 = train_rq_vae(
        dataset,
        rq_config=rq_cfg,
        train_config=RQVAETrainConfig(
            epochs=warmup_epochs,
            batch_size=128,
            lr=3e-3,
            revive_every=15,
        ),
        device=device,
        seed=seed,
    )

    # Fix a headroom-safe max_disambig_size so vocab stays constant across ETEGRec refreshes
    max_disambig = max(stage1.vocab.max_disambig_size + 4, 16)
    vocab = RecVocab(
        num_levels=rq_cfg.num_levels,
        codebook_size=rq_cfg.codebook_size,
        max_disambig_size=max_disambig,
        num_categories=dataset.num_categories,
    )
    init_index, init_diag = build_capacity_bounded_sid_index(
        stage1.rq_vae,
        dataset.embeddings,
        [it.item_id for it in dataset.catalog],
        max_disambig_size=max_disambig,
    )
    init_rq_state = copy.deepcopy(stage1.rq_vae.state_dict())

    model_cfg = RecModelConfig(
        vocab_size=vocab.vocab_size,
        d_model=int(cfg.get("d_model", 96)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 3)),
        ffn_mult=2.5,
        max_seq_len=96,
        dropout=0.05,
    )
    seed_everything(seed + 7)
    base_model = GenerativeRecTransformer(model_cfg)
    sft_warmup_steps = int(cfg.get("sft_warmup_steps", 48))
    if sft_warmup_steps > 0:
        _train_decoupled_matched_steps(
            base_model,
            dataset,
            init_index,
            vocab,
            total_steps=sft_warmup_steps,
            batch_size=int(cfg.get("batch_size", 64)),
            lr=float(cfg.get("recommender_lr", 2.0e-3)),
            weight_decay=1e-3,
            device=device,
            seed=seed + 9,
        )
    init_model_state = copy.deepcopy(base_model.state_dict())

    num_rounds = int(cfg.get("num_rounds", 5))
    tok_steps = int(cfg.get("tokenizer_steps_per_round", 4))
    rec_steps = int(cfg.get("recommender_steps_per_round", 24))
    batch_size = int(cfg.get("batch_size", 64))
    tok_lr = float(cfg.get("tokenizer_lr", 2.5e-4))
    rec_lr = float(cfg.get("recommender_lr", 1.8e-3))
    sia_w = float(cfg.get("sia_weight", 0.20))
    psa_w = float(cfg.get("psa_weight", 0.25))
    bal_w = float(cfg.get("balance_weight", 0.15))
    top_k = int(cfg.get("top_k", 10))
    beam_size = int(cfg.get("beam_size", 14))
    total_rec_steps = num_rounds * rec_steps

    records: list[ETEGRecAblationRecord] = []
    round_logs_out: dict[str, list[dict[str, Any]]] = {}

    # ── 1. Decoupled Baseline (Frozen Stage-1 RQ-VAE + Matched SFT Steps) ───────
    dec_model = GenerativeRecTransformer(model_cfg)
    dec_model.load_state_dict(copy.deepcopy(init_model_state))
    dec_final_loss = _train_decoupled_matched_steps(
        dec_model,
        dataset,
        init_index,
        vocab,
        total_steps=total_rec_steps,
        batch_size=batch_size,
        lr=rec_lr,
        weight_decay=1e-3,
        device=device,
        seed=seed + 11,
    )
    dec_trie = SemanticIDTrie.from_index(init_index, vocab)
    dec_metrics, dec_lat = _evaluate_model_on_sessions(
        dec_model,
        dataset,
        init_index,
        vocab,
        dec_trie,
        system_name="decoupled_sft",
        top_k=top_k,
        beam_size=beam_size,
    )
    records.append(
        ETEGRecAblationRecord(
            system_name="decoupled_sft",
            display_name=ETEGREC_SYSTEM_DISPLAY["decoupled_sft"],
            ndcg_at_10=dec_metrics["ndcg_at_k"],
            recall_at_10=dec_metrics["recall_at_k"],
            cold_start_recall_at_10=dec_metrics["cold_start_recall_at_k"],
            valid_sid_rate=dec_metrics["valid_sid_rate"],
            constraint_compliance=dec_metrics["constraint_compliance"],
            category_diversity=dec_metrics["category_diversity"],
            codebook_utilization=init_diag.mean_codebook_utilization,
            sid_change_rate=0.0,
            final_rec_loss=dec_final_loss,
            mean_latency_ms=dec_lat,
        )
    )

    # ── 2. ETEGRec Alternating (L_SIA + L_PSA + L_bal + Compressed CSR Trie) ────
    alt_rq = RQVAE(rq_cfg)
    alt_rq.load_state_dict(copy.deepcopy(init_rq_state))
    alt_model = GenerativeRecTransformer(model_cfg)
    alt_model.load_state_dict(copy.deepcopy(init_model_state))
    alt_trainer = ETEGRecJointTrainer(
        alt_rq,
        alt_model,
        vocab,
        config=ETEGRecConfig(
            align_dim=32,
            sia_weight=sia_w,
            psa_weight=psa_w,
            balance_weight=bal_w,
            mode="alternating",
        ),
        train_config=ETEGRecTrainConfig(
            num_rounds=num_rounds,
            tokenizer_steps_per_round=tok_steps,
            recommender_steps_per_round=rec_steps,
            batch_size=batch_size,
            tokenizer_lr=tok_lr,
            recommender_lr=rec_lr,
            weight_decay=1e-3,
        ),
        device=device,
    )
    alt_artifacts = alt_trainer.fit(dataset, init_index, seed=seed + 11)
    round_logs_out["etegrec_alternating"] = [lg.to_dict() for lg in alt_artifacts.round_logs]
    alt_metrics, alt_lat = _evaluate_model_on_sessions(
        alt_artifacts.model,
        dataset,
        alt_artifacts.sid_index,
        vocab,
        alt_artifacts.trie,
        system_name="etegrec_alternating",
        top_k=top_k,
        beam_size=beam_size,
    )
    alt_drift = sum(
        1
        for iid in init_index.item_to_sid
        if init_index.item_to_sid[iid][:-1] != alt_artifacts.sid_index.item_to_sid[iid][:-1]
    ) / float(max(1, len(init_index.item_to_sid)))
    records.append(
        ETEGRecAblationRecord(
            system_name="etegrec_alternating",
            display_name=ETEGREC_SYSTEM_DISPLAY["etegrec_alternating"],
            ndcg_at_10=alt_metrics["ndcg_at_k"],
            recall_at_10=alt_metrics["recall_at_k"],
            cold_start_recall_at_10=alt_metrics["cold_start_recall_at_k"],
            valid_sid_rate=alt_metrics["valid_sid_rate"],
            constraint_compliance=alt_metrics["constraint_compliance"],
            category_diversity=alt_metrics["category_diversity"],
            codebook_utilization=alt_artifacts.diagnostics.mean_codebook_utilization,
            sid_change_rate=alt_drift,
            final_rec_loss=alt_artifacts.round_logs[-1].rec_loss,
            mean_latency_ms=alt_lat,
        )
    )

    # ── 3. ETEGRec Joint (Simultaneous Coupled Tokenizer + Policy Updates) ──────
    jnt_rq = RQVAE(rq_cfg)
    jnt_rq.load_state_dict(copy.deepcopy(init_rq_state))
    jnt_model = GenerativeRecTransformer(model_cfg)
    jnt_model.load_state_dict(copy.deepcopy(init_model_state))
    jnt_trainer = ETEGRecJointTrainer(
        jnt_rq,
        jnt_model,
        vocab,
        config=ETEGRecConfig(
            align_dim=32,
            sia_weight=sia_w,
            psa_weight=psa_w,
            balance_weight=bal_w,
            mode="joint",
        ),
        train_config=ETEGRecTrainConfig(
            num_rounds=num_rounds,
            tokenizer_steps_per_round=tok_steps,
            recommender_steps_per_round=rec_steps,
            batch_size=batch_size,
            tokenizer_lr=tok_lr,
            recommender_lr=rec_lr,
            weight_decay=1e-3,
        ),
        device=device,
    )
    jnt_artifacts = jnt_trainer.fit(dataset, init_index, seed=seed + 11)
    round_logs_out["etegrec_joint"] = [lg.to_dict() for lg in jnt_artifacts.round_logs]
    jnt_metrics, jnt_lat = _evaluate_model_on_sessions(
        jnt_artifacts.model,
        dataset,
        jnt_artifacts.sid_index,
        vocab,
        jnt_artifacts.trie,
        system_name="etegrec_joint",
        top_k=top_k,
        beam_size=beam_size,
    )
    jnt_drift = sum(
        1
        for iid in init_index.item_to_sid
        if init_index.item_to_sid[iid][:-1] != jnt_artifacts.sid_index.item_to_sid[iid][:-1]
    ) / float(max(1, len(init_index.item_to_sid)))
    records.append(
        ETEGRecAblationRecord(
            system_name="etegrec_joint",
            display_name=ETEGREC_SYSTEM_DISPLAY["etegrec_joint"],
            ndcg_at_10=jnt_metrics["ndcg_at_k"],
            recall_at_10=jnt_metrics["recall_at_k"],
            cold_start_recall_at_10=jnt_metrics["cold_start_recall_at_k"],
            valid_sid_rate=jnt_metrics["valid_sid_rate"],
            constraint_compliance=jnt_metrics["constraint_compliance"],
            category_diversity=jnt_metrics["category_diversity"],
            codebook_utilization=jnt_artifacts.diagnostics.mean_codebook_utilization,
            sid_change_rate=jnt_drift,
            final_rec_loss=jnt_artifacts.round_logs[-1].rec_loss,
            mean_latency_ms=jnt_lat,
        )
    )

    # ── 4. End-to-End ETEGRec Alternating + Compressed CSR Trie + Sink-KIVI 4-bit ─
    kv_metrics, kv_lat = _evaluate_model_on_sessions(
        alt_artifacts.model,
        dataset,
        alt_artifacts.sid_index,
        vocab,
        alt_artifacts.trie,
        system_name="etegrec_sink_kivi_int4",
        top_k=top_k,
        beam_size=beam_size,
        use_kv_quantizer="sink_kivi_int4",
        group_size=16,
        num_sink_tokens=4,
        recent_window=12,
    )
    records.append(
        ETEGRecAblationRecord(
            system_name="etegrec_sink_kivi_int4",
            display_name=ETEGREC_SYSTEM_DISPLAY["etegrec_sink_kivi_int4"],
            ndcg_at_10=kv_metrics["ndcg_at_k"],
            recall_at_10=kv_metrics["recall_at_k"],
            cold_start_recall_at_10=kv_metrics["cold_start_recall_at_k"],
            valid_sid_rate=kv_metrics["valid_sid_rate"],
            constraint_compliance=kv_metrics["constraint_compliance"],
            category_diversity=kv_metrics["category_diversity"],
            codebook_utilization=alt_artifacts.diagnostics.mean_codebook_utilization,
            sid_change_rate=alt_drift,
            final_rec_loss=alt_artifacts.round_logs[-1].rec_loss,
            mean_latency_ms=kv_lat,
        )
    )

    meta = {
        "num_items": len(dataset.catalog),
        "num_train_sessions": len(dataset.train_sessions),
        "num_test_sessions": len(dataset.test_sessions),
        "num_rounds": num_rounds,
        "tokenizer_steps_per_round": tok_steps,
        "recommender_steps_per_round": rec_steps,
        "matched_recommender_steps": total_rec_steps,
        "sia_weight": sia_w,
        "psa_weight": psa_w,
        "balance_weight": bal_w,
        "top_k": top_k,
        "beam_size": beam_size,
    }
    return meta, records, round_logs_out, alt_artifacts.sid_index, vocab, alt_artifacts.trie


def run_rec_agent_scale_benchmark(
    config: dict[str, Any],
    *,
    device_override: str | None = None,
    generate_plots: bool = True,
    base_dir: str | Path | None = None,
) -> RecAgentScaleReport:
    """Run all three Sprint 2 scale co-design benchmark suites and persist artifacts."""
    t_start = time.perf_counter()
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    hw_cfg = config.get("hardware", {})
    pref_device = device_override or str(hw_cfg.get("device", "auto"))
    device = resolve_device(pref_device)
    kv_dtype = _resolve_dtype(str(hw_cfg.get("kv_dtype", "float16")), device)
    dev_info = collect_device_info(device)
    hw_dict = dev_info.to_dict()
    hw_dict["kv_dtype"] = str(kv_dtype).replace("torch.", "")

    root_dir = Path(base_dir) if base_dir is not None else Path.cwd()

    # Build shared deterministic recommendation dataset for Suites B & C
    ds_cfg = config.get("dataset", {})
    dataset = StructuredRecBenchmark(
        StructuredBenchmarkConfig(
            num_items=int(ds_cfg.get("num_items", 512)),
            num_categories=int(ds_cfg.get("num_categories", 8)),
            subclusters_per_category=int(ds_cfg.get("subclusters_per_category", 4)),
            embed_dim=int(ds_cfg.get("embed_dim", 64)),
            cold_start_ratio=float(ds_cfg.get("cold_start_ratio", 0.20)),
            out_of_stock_ratio=float(ds_cfg.get("out_of_stock_ratio", 0.16)),
            num_train_sessions=int(ds_cfg.get("num_train_sessions", 1200)),
            num_val_sessions=int(ds_cfg.get("num_val_sessions", 120)),
            num_test_sessions=int(ds_cfg.get("num_test_sessions", 180)),
            history_len=int(ds_cfg.get("history_len", 6)),
            max_relevant_items=int(ds_cfg.get("max_relevant_items", 12)),
            seed=seed,
        )
    ).build()

    # ── Suite A: Million-Scale Compressed CSR Trie ──────────────────────────────
    t0 = time.perf_counter()
    suite_a_meta, suite_a_records = run_suite_a_trie_scaling(config.get("suite_a", {}), seed=seed)
    t_suite_a = time.perf_counter() - t0

    # ── Suite C: ETEGRec vs Decoupled Ablation (produces synchronized SID index & CSR trie) ─
    t0 = time.perf_counter()
    suite_c_meta, suite_c_records, suite_c_logs, sid_index, vocab, csr_trie = (
        run_suite_c_etegrec_ablation(
            config.get("suite_c", {}),
            dataset=dataset,
            device=device,
            seed=seed,
        )
    )
    t_suite_c = time.perf_counter() - t0

    # ── Suite B: Long-History rec_agent x Sink-KIVI Co-Design ───────────────────
    t0 = time.perf_counter()
    suite_b_meta, suite_b_latency, suite_b_fidelity = run_suite_b_kv_codesign(
        config.get("suite_b", {}),
        dataset=dataset,
        sid_index=sid_index,
        vocab=vocab,
        csr_trie=csr_trie,
        device=device,
        dtype=kv_dtype,
        seed=seed,
    )
    t_suite_b = time.perf_counter() - t0

    timings_sec = {
        "suite_a_trie_sec": t_suite_a,
        "suite_b_kv_sec": t_suite_b,
        "suite_c_etegrec_sec": t_suite_c,
        "total_sec": time.perf_counter() - t_start,
    }

    report = RecAgentScaleReport(
        suite_name=str(config.get("suite_name", "rec_agent_scale_local")),
        hardware=hw_dict,
        config={
            "seed": seed,
            "device": str(device),
            "kv_dtype": hw_dict["kv_dtype"],
        },
        timings_sec=timings_sec,
        suite_a_meta=suite_a_meta,
        suite_a_records=suite_a_records,
        suite_b_meta=suite_b_meta,
        suite_b_latency=suite_b_latency,
        suite_b_fidelity=suite_b_fidelity,
        suite_c_meta=suite_c_meta,
        suite_c_records=suite_c_records,
        suite_c_round_logs=suite_c_logs,
    )

    out_cfg = config.get("outputs", {})
    json_rel = out_cfg.get("json_path")
    if json_rel:
        report.save_json(root_dir / json_rel)

    if generate_plots:
        chart_rel = out_cfg.get("chart_path")
        if chart_rel:
            render_rec_agent_scale_chart(report, root_dir / chart_rel)

    return report


def _setup_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.1,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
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


def _format_count_label(n: int) -> str:
    if n >= 1_000_000:
        return f"{n // 1_000_000}M" if n % 1_000_000 == 0 else f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n // 1_000}K" if n % 1_000 == 0 else f"{n / 1e3:.1f}K"
    return str(n)


def render_rec_agent_scale_chart(
    report: RecAgentScaleReport,
    output_path: str | Path,
) -> Path:
    """Render publication-grade 300-DPI 4-panel Rec-Agent scale & Sink-KIVI co-design figure."""
    _setup_matplotlib_style()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16.2, 10.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 1.04],
        width_ratios=[1.0, 1.04],
        hspace=0.37,
        wspace=0.25,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ── Panel A: Million-Scale Prefix-Trie Memory Footprint (Log-Log) ───────────
    ax_a.set_facecolor("#F8FAFC")
    recs_a = list(report.suite_a_records)
    ns_all = [r.num_items for r in recs_a]
    csr_mbs = [r.csr_total_mb for r in recs_a]
    ptr_full_pts = [
        (r.num_items, r.pointer_full_mb) for r in recs_a if r.pointer_full_mb is not None
    ]
    ptr_str_pts = [
        (r.num_items, r.pointer_struct_mb) for r in recs_a if r.pointer_struct_mb is not None
    ]

    if ptr_full_pts:
        ax_a.plot(
            [p[0] for p in ptr_full_pts],
            [p[1] for p in ptr_full_pts],
            color="#DC2626",
            marker="s",
            linewidth=2.3,
            markersize=6.8,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.9,
            label="Pointer Trie (Full w/ Bitmasks)",
            zorder=5,
        )
    if ptr_str_pts:
        ax_a.plot(
            [p[0] for p in ptr_str_pts],
            [p[1] for p in ptr_str_pts],
            color="#EA580C",
            marker="D",
            linestyle="--",
            linewidth=2.0,
            markersize=6.2,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.9,
            label="Pointer Trie (Structure-Only)",
            zorder=4,
        )
    ax_a.plot(
        ns_all,
        csr_mbs,
        color="#2563EB",
        marker="o",
        linewidth=2.8,
        markersize=7.6,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.9,
        label="Compressed CSR + Bitset (Ours)",
        zorder=6,
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xticks(ns_all)
    ax_a.set_xticklabels([_format_count_label(n) for n in ns_all], fontsize=8.6)
    ax_a.set_xlim(min(ns_all) * 0.65, max(ns_all) * 1.85)
    min_y_a = min(csr_mbs) * 0.55
    max_y_a = max([*csr_mbs, *(p[1] for p in ptr_full_pts)], default=50.0) * 3.8
    ax_a.set_ylim(min_y_a, max_y_a)

    # Callout at max pointer point (memory reduction) and 1M CSR point
    max_ptr_rec = next((r for r in reversed(recs_a) if r.pointer_full_mb is not None), None)
    if max_ptr_rec is not None and max_ptr_rec.pointer_full_mb is not None:
        ax_a.annotate(
            f"N={_format_count_label(max_ptr_rec.num_items)} Pointer:\n"
            f"{max_ptr_rec.pointer_full_mb:.1f} MiB ({max_ptr_rec.mem_reduction_vs_full:.1f}× larger)",
            xy=(max_ptr_rec.num_items, max_ptr_rec.pointer_full_mb),
            xytext=(max_ptr_rec.num_items * 2.1, max_ptr_rec.pointer_full_mb * 1.45),
            fontsize=7.9,
            fontweight="bold",
            color="#991B1B",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#FEF2F2",
                "edgecolor": "#DC2626",
                "lw": 1.0,
            },
            arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.25},
            zorder=9,
        )

    last_a = recs_a[-1]
    ax_a.annotate(
        f"N={_format_count_label(last_a.num_items)} CSR + Bitset\n"
        f"{last_a.csr_total_mb:.2f} MiB ({last_a.csr_bytes_per_item:.1f} B/item)\n"
        f"Build {last_a.csr_build_ms:.0f} ms · 5% OOS {last_a.csr_oos_toggle_5pct_ms:.1f} ms",
        xy=(last_a.num_items, last_a.csr_total_mb),
        xytext=(0.43, 0.15),
        textcoords="axes fraction",
        fontsize=7.9,
        fontweight="bold",
        color="#1E3A8A",
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#EFF6FF",
            "edgecolor": "#2563EB",
            "lw": 1.15,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": "#2563EB",
            "lw": 1.3,
            "connectionstyle": "arc3,rad=0.20",
        },
        zorder=10,
    )

    ax_a.set_xlabel("Catalog Size (Unique 4-Level Semantic IDs, Log Scale)")
    ax_a.set_ylabel("Trie Memory Footprint (MiB, Log ↓)")
    ax_a.set_title("A. Million-Scale Compressed CSR/Bitset Prefix-Trie Scaling", pad=10)
    ax_a.grid(True, which="major", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper left", fontsize=7.9, framealpha=0.96)

    # ── Panel B: Long-History Serving Latency Scaling (S = 256 -> 2048) ─────────
    ax_b.set_facecolor("#F8FAFC")
    seq_lens = sorted({r.seq_len for r in report.suite_b_latency})
    x_idx_b = np.arange(len(seq_lens), dtype=float)
    by_sm = {(r.seq_len, r.method): r for r in report.suite_b_latency}

    lat_styles: list[tuple[str, str, dict[str, Any]]] = [
        (
            "uncached_fp16",
            "Uncached Recompute (O(B·S²))",
            {"color": "#475569", "marker": "s", "ls": "-", "lw": 2.3, "ms": 6.8, "z": 4},
        ),
        (
            "kv_fp16",
            "FP16 Prefix KV + CSR Trie",
            {"color": "#7C3AED", "marker": "D", "ls": "--", "lw": 2.1, "ms": 6.5, "z": 5},
        ),
        (
            "kv_sink_kivi_int4",
            "Sink-KIVI 4-bit + CSR (Ours)",
            {"color": "#2563EB", "marker": "o", "ls": "-", "lw": 2.8, "ms": 7.8, "z": 7},
        ),
        (
            "kv_sink_kivi_int2",
            "Sink-KIVI 2-bit + CSR (Ours)",
            {"color": "#0D9488", "marker": "^", "ls": ":", "lw": 2.2, "ms": 7.0, "z": 6},
        ),
    ]

    max_ms = max((r.median_ms for r in report.suite_b_latency), default=10.0)
    for m_key, m_label, st in lat_styles:
        pts = [by_sm[(s, m_key)] for s in seq_lens if (s, m_key) in by_sm]
        if not pts:
            continue
        xs = [x_idx_b[seq_lens.index(p.seq_len)] for p in pts]
        ys = [p.median_ms for p in pts]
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

    if seq_lens:
        s_max = seq_lens[-1]
        x_end = x_idx_b[-1]
        if (s_max, "uncached_fp16") in by_sm:
            r_u = by_sm[(s_max, "uncached_fp16")]
            ax_b.text(
                x_end - 0.05,
                r_u.median_ms + max_ms * 0.03,
                f"{r_u.median_ms:.1f} ms (1.0×)",
                ha="right",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#334155",
            )
        if (s_max, "kv_sink_kivi_int4") in by_sm:
            r_k4 = by_sm[(s_max, "kv_sink_kivi_int4")]
            ax_b.annotate(
                f"Sink-KIVI 4-bit @ S={s_max}\n"
                f"{r_k4.median_ms:.1f} ms ({r_k4.speedup_vs_uncached:.2f}× speedup)\n"
                f"{r_k4.kv_compression_ratio:.2f}× KV compression",
                xy=(x_end, r_k4.median_ms),
                xytext=(0.44, 0.62),
                textcoords="axes fraction",
                fontsize=7.9,
                fontweight="bold",
                color="#1E3A8A",
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": "#EFF6FF",
                    "edgecolor": "#2563EB",
                    "lw": 1.15,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#2563EB",
                    "lw": 1.3,
                    "connectionstyle": "arc3,rad=0.18",
                },
                zorder=10,
            )

    sb = report.suite_b_meta
    ax_b.set_xticks(x_idx_b)
    ax_b.set_xticklabels([f"S={s}" for s in seq_lens], fontsize=8.8)
    ax_b.set_xlim(-0.22, max(0.22, x_idx_b[-1] + 0.30) if len(x_idx_b) else 1.0)
    ax_b.set_ylim(0.0, max_ms * 1.18)
    ax_b.set_xlabel("User Behavior Prompt Length (Lifelong History + <THINK> Tokens)")
    ax_b.set_ylabel("Constrained Beam Decode Latency (ms ↓)")
    ax_b.set_title(
        f"B. Long-History rec_agent × Sink-KIVI Latency (Beam={sb.get('beam_size')}, Top-{sb.get('top_k')})",
        pad=10,
    )
    ax_b.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper left", fontsize=7.9, framealpha=0.96)

    # ── Panel C: KV Quantization Co-Design Frontier @ S=max_seq (Dual-Axis) ─────
    ax_c.set_facecolor("#F8FAFC")
    recs_c = list(report.suite_b_fidelity)
    x_c = np.arange(len(recs_c), dtype=float)
    kv_mbs = [r.kv_served_mb for r in recs_c]
    overlaps = [r.top10_overlap_pct for r in recs_c]

    bar_colors_c: list[str] = []
    for r in recs_c:
        if r.method == "kv_fp16":
            bar_colors_c.append("#94A3B8")
        elif r.method == "kv_naive_int4":
            bar_colors_c.append("#F87171")
        elif r.method == "kv_naive_int2":
            bar_colors_c.append("#DC2626")
        elif r.method == "kv_sink_kivi_int4":
            bar_colors_c.append("#2563EB")
        else:
            bar_colors_c.append("#0D9488")

    bars_c = ax_c.bar(
        x_c,
        kv_mbs,
        width=0.52,
        color=bar_colors_c,
        edgecolor="#FFFFFF",
        linewidth=1.0,
        alpha=0.92,
        zorder=3,
    )
    max_kv_c = max(kv_mbs, default=32.0)
    ax_c.set_ylim(0.0, max_kv_c * 1.65)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([r.short_label for r in recs_c], fontsize=8.3)
    ax_c.set_ylabel(
        f"Served KV Cache ({sb.get('served_num_layers')}L × B={sb.get('served_batch_size')}, MiB ↓)",
        color="#1E293B",
    )
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_c.spines["top"].set_visible(False)

    for bar, rec in zip(bars_c, recs_c, strict=True):
        is_ours = rec.method in ("kv_sink_kivi_int4", "kv_sink_kivi_int2")
        if rec.kv_served_mb >= max_kv_c * 0.85:
            # Place tall FP16 baseline label inside the bar so the 100% curve marker never overlaps
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                rec.kv_served_mb - max_kv_c * 0.055,
                f"{rec.kv_served_mb:.1f} MiB\n({rec.kv_compression_ratio:.2f}×)",
                ha="center",
                va="top",
                fontsize=7.8,
                fontweight="bold",
                color="#FFFFFF",
                zorder=6,
            )
        else:
            txt_col = (
                "#1E3A8A"
                if rec.method == "kv_sink_kivi_int4"
                else ("#0F766E" if rec.method == "kv_sink_kivi_int2" else "#334155")
            )
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                rec.kv_served_mb + max_kv_c * 0.025,
                f"{rec.kv_served_mb:.1f} MiB\n({rec.kv_compression_ratio:.2f}×)",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if is_ours else "normal",
                color=txt_col,
                zorder=5,
            )

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color("#EA580C")
    ax_c2.spines["right"].set_linewidth(1.1)
    min_ov_c = min(overlaps, default=80.0)
    y2_lo = max(40.0, min(80.0, math.floor((min_ov_c - 18.0) / 5.0) * 5.0))
    ax_c2.set_ylim(y2_lo, 116.0)
    ax_c2.set_yticks([t for t in [50, 60, 70, 80, 90, 100] if t >= y2_lo - 0.5])
    ax_c2.set_ylabel("Top-10 Beam Overlap vs. FP16 (%) ↑", color="#C2410C")
    ax_c2.tick_params(axis="y", colors="#C2410C")

    ax_c2.plot(
        x_c,
        overlaps,
        color="#EA580C",
        marker="o",
        linewidth=2.3,
        markersize=7.2,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.9,
        zorder=8,
    )

    y2_span = 116.0 - y2_lo
    for xv, ov, rec in zip(x_c, overlaps, recs_c, strict=True):
        place_below = rec.method in ("kv_naive_int4", "kv_naive_int2")
        y_txt = ov - y2_span * 0.085 if place_below else ov + y2_span * 0.075
        va_txt = "top" if place_below else "bottom"
        ax_c2.text(
            xv,
            y_txt,
            f"Top10 {ov:.1f}%\nL2 {rec.logit_rel_l2_err:.4f}",
            ha="center",
            va=va_txt,
            fontsize=7.2,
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

    ax_c.set_title(
        f"C. KV Quantization Fidelity @ S={sb.get('max_seq_len')} "
        f"(Sink={sb.get('num_sink_tokens')}, Recent={sb.get('recent_window')} FP16)",
        pad=10,
    )
    legend_handles_c = [
        mpatches.Patch(color="#94A3B8", label="FP16"),
        mpatches.Patch(color="#2563EB", label="Sink-KIVI 4b"),
        mpatches.Patch(color="#0D9488", label="Sink-KIVI 2b"),
        mpatches.Patch(color="#DC2626", label="Naive Per-Token"),
        plt.Line2D(
            [0], [0], color="#EA580C", marker="o", lw=2.0, markersize=5.5, label="Top-10 Overlap"
        ),
    ]
    ax_c.legend(
        handles=legend_handles_c,
        loc="upper right",
        fontsize=7.4,
        ncol=3,
        framealpha=0.96,
    )

    # ── Panel D: ETEGRec Joint Alignment vs. Decoupled Training Ablation ────────
    ax_d.set_facecolor("#F8FAFC")
    recs_d = list(report.suite_c_records)
    x_d = np.arange(len(recs_d), dtype=float)
    w_bar = 0.24

    ndcgs = [r.ndcg_at_10 for r in recs_d]
    recalls = [r.recall_at_10 for r in recs_d]
    cold_r = [r.cold_start_recall_at_10 for r in recs_d]

    b1 = ax_d.bar(
        x_d - w_bar,
        ndcgs,
        width=w_bar,
        color="#2563EB",
        edgecolor="#FFFFFF",
        linewidth=0.8,
        label="NDCG@10 ↑",
        zorder=3,
    )
    b2 = ax_d.bar(
        x_d,
        recalls,
        width=w_bar,
        color="#0D9488",
        edgecolor="#FFFFFF",
        linewidth=0.8,
        label="Recall@10 ↑",
        zorder=3,
    )
    b3 = ax_d.bar(
        x_d + w_bar,
        cold_r,
        width=w_bar,
        color="#7C3AED",
        edgecolor="#FFFFFF",
        linewidth=0.8,
        label="Cold-Start R@10 ↑",
        zorder=3,
    )

    max_m_d = max([*ndcgs, *recalls, *cold_r, 0.50])
    ax_d.set_ylim(0.0, min(1.26, max_m_d * 1.38))
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([r.display_name for r in recs_d], fontsize=8.3)
    ax_d.set_ylabel("Held-Out Test Recommendation Quality ↑")
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    for bars_grp, vals, col in (
        (b1, ndcgs, "#1E3A8A"),
        (b2, recalls, "#0F766E"),
        (b3, cold_r, "#5B21B6"),
    ):
        for bar, val in zip(bars_grp, vals, strict=True):
            ax_d.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max_m_d * 0.022,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=col,
                zorder=5,
            )

    # Summary badge showing matched compute, 100% Valid-SID & Compliance, and SID co-adaptation
    dec_r = next((r for r in recs_d if r.system_name == "decoupled_sft"), None)
    alt_r = next((r for r in recs_d if r.system_name == "etegrec_alternating"), None)
    if dec_r is not None and alt_r is not None:
        delta_ndcg = (alt_r.ndcg_at_10 - dec_r.ndcg_at_10) * 100.0
        sign = "+" if delta_ndcg >= 0.0 else ""
        badge = (
            f"Matched {report.suite_c_meta.get('matched_recommender_steps')} Rec Steps · "
            f"100% Valid-SID & Compliance\n"
            f"ETEGRec Alt vs Decoupled: {sign}{delta_ndcg:.2f} pts NDCG@10 · "
            f"CB Util {alt_r.codebook_utilization * 100:.0f}% · SID Drift {alt_r.sid_change_rate * 100:.1f}%"
        )
        ax_d.text(
            0.02,
            0.96,
            badge,
            transform=ax_d.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            color="#0F172A",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#FFFFFF",
                "edgecolor": "#CBD5E1",
                "lw": 0.9,
                "alpha": 0.96,
            },
            zorder=9,
        )

    ax_d.set_title("D. ETEGRec Joint Alignment vs. Decoupled SFT & Sink-KIVI Serving", pad=10)
    ax_d.legend(
        loc="upper right", bbox_to_anchor=(0.99, 0.80), fontsize=7.6, ncol=1, framealpha=0.96
    )

    hw = report.hardware
    fig.suptitle(
        "Antares Lab · Generative Rec-Agent Scale Co-Design: CSR/Bitset Trie × Sink-KIVI × ETEGRec",
        fontsize=13.4,
        fontweight="bold",
        color="#0F172A",
        y=0.978,
    )
    footer = (
        f"Real Measured Benchmark · {hw.get('device_name')} · PyTorch {hw.get('torch_version')} · "
        f"KV Dtype={hw.get('kv_dtype')} · 1M CSR Trie · Long-History S={sb.get('seq_lens')} · "
        f"Sink-KIVI (G={sb.get('group_size')}, Sink={sb.get('num_sink_tokens')}, Recent={sb.get('recent_window')}) · "
        f"Seed={report.config.get('seed')}"
    )
    fig.text(0.5, 0.011, footer, ha="center", va="bottom", fontsize=8.2, color="#475569")

    fig.subplots_adjust(left=0.06, right=0.94, top=0.908, bottom=0.088)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
