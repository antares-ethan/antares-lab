"""Synchronized wall-clock latency and accelerator memory profiler."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from antares_lab.core.device import (
    get_memory_stats_mb,
    reset_peak_memory_stats,
    synchronize_device,
)


@dataclass(frozen=True)
class LatencyStats:
    """Summary timing and memory statistics for a profiled callable."""

    median_ms: float
    mean_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    warmup_runs: int
    timed_runs: int
    device: str
    peak_memory_mb: float | None = None
    driver_memory_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "median_ms": round(self.median_ms, 4),
            "mean_ms": round(self.mean_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "min_ms": round(self.min_ms, 4),
            "max_ms": round(self.max_ms, 4),
            "std_ms": round(self.std_ms, 4),
            "warmup_runs": self.warmup_runs,
            "timed_runs": self.timed_runs,
            "device": self.device,
            "peak_memory_mb": (
                round(self.peak_memory_mb, 3) if self.peak_memory_mb is not None else None
            ),
            "driver_memory_mb": (
                round(self.driver_memory_mb, 3) if self.driver_memory_mb is not None else None
            ),
        }


def profile_callable(
    fn: Callable[[], Any],
    device: torch.device,
    *,
    warmup: int = 10,
    repeats: int = 30,
) -> LatencyStats:
    """Measure synchronized wall-clock latency and memory for ``fn`` on ``device``.

    Synchronizes accelerator queues before and after every timed invocation so
    reported latencies accurately reflect kernel execution rather than async enqueue time.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")
    if repeats <= 0:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")

    for _ in range(warmup):
        fn()
    synchronize_device(device)

    reset_peak_memory_stats(device)
    synchronize_device(device)

    samples_ms: list[float] = []
    peak_alloc_mb: float | None = None
    peak_driver_mb: float | None = None

    for _ in range(repeats):
        synchronize_device(device)
        t0 = time.perf_counter()
        fn()
        synchronize_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)

        alloc_mb, driver_mb = get_memory_stats_mb(device)
        if alloc_mb is not None:
            peak_alloc_mb = alloc_mb if peak_alloc_mb is None else max(peak_alloc_mb, alloc_mb)
        if driver_mb is not None:
            peak_driver_mb = driver_mb if peak_driver_mb is None else max(peak_driver_mb, driver_mb)

    arr = np.asarray(samples_ms, dtype=np.float64)
    return LatencyStats(
        median_ms=float(np.median(arr)),
        mean_ms=float(np.mean(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        std_ms=float(np.std(arr)),
        warmup_runs=warmup,
        timed_runs=repeats,
        device=str(device),
        peak_memory_mb=peak_alloc_mb,
        driver_memory_mb=peak_driver_mb,
    )
