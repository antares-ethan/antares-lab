"""Core infrastructure: device resolution, deterministic seeding, profiling, and reporting."""

from antares_lab.core.device import (
    DeviceInfo,
    collect_device_info,
    get_memory_stats_mb,
    is_mps_available,
    reset_peak_memory_stats,
    resolve_device,
    synchronize_device,
)
from antares_lab.core.profiler import LatencyStats, profile_callable
from antares_lab.core.reporter import BenchmarkRecord, BenchmarkReport
from antares_lab.core.seed import seed_everything

__all__ = [
    "BenchmarkRecord",
    "BenchmarkReport",
    "DeviceInfo",
    "LatencyStats",
    "collect_device_info",
    "get_memory_stats_mb",
    "is_mps_available",
    "profile_callable",
    "reset_peak_memory_stats",
    "resolve_device",
    "seed_everything",
    "synchronize_device",
]
