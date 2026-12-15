"""Structured JSON and Markdown benchmark reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkRecord:
    """One measured configuration point in a vision token pruning benchmark suite."""

    strategy: str
    seq_len: int
    hidden_dim: int
    keep_ratio: float
    kept_tokens: int
    token_reduction_pct: float
    kv_cache_mb: float
    kv_cache_reduction_pct: float
    prune_median_ms: float
    prefill_median_ms: float
    e2e_median_ms: float
    e2e_p95_ms: float
    prefill_speedup: float
    e2e_speedup: float
    pooled_cosine_sim: float
    query_attn_cosine_sim: float
    query_attn_rel_l2_err: float
    foreground_recall: float
    peak_memory_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "seq_len": self.seq_len,
            "hidden_dim": self.hidden_dim,
            "keep_ratio": self.keep_ratio,
            "kept_tokens": self.kept_tokens,
            "token_reduction_pct": round(self.token_reduction_pct, 2),
            "kv_cache_mb": round(self.kv_cache_mb, 4),
            "kv_cache_reduction_pct": round(self.kv_cache_reduction_pct, 2),
            "prune_median_ms": round(self.prune_median_ms, 4),
            "prefill_median_ms": round(self.prefill_median_ms, 4),
            "e2e_median_ms": round(self.e2e_median_ms, 4),
            "e2e_p95_ms": round(self.e2e_p95_ms, 4),
            "prefill_speedup": round(self.prefill_speedup, 4),
            "e2e_speedup": round(self.e2e_speedup, 4),
            "pooled_cosine_sim": round(self.pooled_cosine_sim, 5),
            "query_attn_cosine_sim": round(self.query_attn_cosine_sim, 5),
            "query_attn_rel_l2_err": round(self.query_attn_rel_l2_err, 5),
            "foreground_recall": round(self.foreground_recall, 5),
            "peak_memory_mb": (
                round(self.peak_memory_mb, 3) if self.peak_memory_mb is not None else None
            ),
        }


@dataclass
class BenchmarkReport:
    """Complete reproducible benchmark payload with hardware metadata and measurements."""

    suite_name: str
    hardware: dict[str, Any]
    config: dict[str, Any]
    records: list[BenchmarkRecord] = field(default_factory=list)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "timestamp_utc": self.timestamp_utc,
            "hardware": self.hardware,
            "config": self.config,
            "records": [r.to_dict() for r in self.records],
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    def to_markdown_table(self, seq_len: int | None = None) -> str:
        """Render a clean GitHub-Flavored Markdown table from measured records."""
        rows = (
            [r for r in self.records if r.seq_len == seq_len]
            if seq_len is not None
            else list(self.records)
        )
        header = [
            "| Strategy | N | Keep | Kept Tokens | KV Cache (MB) | Prefill (ms) | E2E Median / P95 (ms) | E2E Speedup | Pooled Cos | Query Attn Cos | FG Recall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        body: list[str] = []
        for r in rows:
            body.append(
                f"| `{r.strategy}` | {r.seq_len} | {round(r.keep_ratio * 100)}% | "
                f"{r.kept_tokens} | {r.kv_cache_mb:.2f} (-{r.kv_cache_reduction_pct:.0f}%) | "
                f"{r.prefill_median_ms:.2f} | {r.e2e_median_ms:.2f} / {r.e2e_p95_ms:.2f} | "
                f"**{r.e2e_speedup:.2f}×** | {r.pooled_cosine_sim:.4f} | "
                f"{r.query_attn_cosine_sim:.4f} | {r.foreground_recall:.1%} |"
            )
        return "\n".join(header + body)
