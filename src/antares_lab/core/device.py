"""Device resolution, synchronization, and hardware metadata helpers."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved execution device and lightweight runtime capabilities."""

    device: torch.device
    device_type: str
    device_name: str
    torch_version: str
    python_version: str
    os_name: str
    cpu_brand: str
    ram_gb: float | None
    mps_available: bool
    cuda_available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "device_type": self.device_type,
            "device_name": self.device_name,
            "torch_version": self.torch_version,
            "python_version": self.python_version,
            "os_name": self.os_name,
            "cpu_brand": self.cpu_brand,
            "ram_gb": round(self.ram_gb, 2) if self.ram_gb is not None else None,
            "mps_available": self.mps_available,
            "cuda_available": self.cuda_available,
        }


def is_mps_available() -> bool:
    """Return True when PyTorch Apple Silicon MPS backend is built and usable."""
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_built() and mps.is_available())


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve an execution device with deterministic priority: CUDA -> MPS -> CPU.

    Args:
        preference: One of ``"auto"``, ``"cuda"``, ``"cuda:<idx>"``, ``"mps"``, or ``"cpu"``.

    Raises:
        ValueError: If an unknown device string is supplied or requested hardware is unavailable.
    """
    normalized = preference.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if is_mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    if normalized == "cpu":
        return torch.device("cpu")

    if normalized == "mps":
        if not is_mps_available():
            raise ValueError("Requested device 'mps', but PyTorch MPS backend is not available.")
        return torch.device("mps")

    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError(
                f"Requested device '{preference}', but CUDA is not available on this host."
            )
        return torch.device(normalized)

    raise ValueError(
        f"Unsupported device preference '{preference}'. Expected 'auto', 'cuda', 'mps', or 'cpu'."
    )


def synchronize_device(device: torch.device) -> None:
    """Block until all queued asynchronous accelerator kernels finish."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and is_mps_available():
        torch.mps.synchronize()


def reset_peak_memory_stats(device: torch.device) -> None:
    """Reset peak memory counters where supported by the accelerator backend."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps" and is_mps_available() and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def get_memory_stats_mb(device: torch.device) -> tuple[float | None, float | None]:
    """Return ``(allocated_or_peak_mb, driver_or_reserved_mb)`` for the given device."""
    mib = 1024.0 * 1024.0
    if device.type == "cuda" and torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated(device) / mib
        peak_reserved = torch.cuda.max_memory_reserved(device) / mib
        return peak_alloc, peak_reserved

    if device.type == "mps" and is_mps_available():
        alloc: float | None = None
        driver: float | None = None
        if hasattr(torch.mps, "current_allocated_memory"):
            alloc = torch.mps.current_allocated_memory() / mib
        if hasattr(torch.mps, "driver_allocated_memory"):
            driver = torch.mps.driver_allocated_memory() / mib
        return alloc, driver

    return None, None


def _read_macos_sysctl(key: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip() or None
    except Exception:
        return None


def _detect_ram_gb() -> float | None:
    raw = _read_macos_sysctl("hw.memsize")
    if raw and raw.isdigit():
        return int(raw) / (1024.0**3)
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return (pages * page_size) / (1024.0**3)
        except Exception:
            return None
    return None


def collect_device_info(device: torch.device) -> DeviceInfo:
    """Collect reproducible host and accelerator metadata for benchmark reports."""
    cpu_brand = _read_macos_sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
    os_name = f"{platform.system()} {platform.release()} ({platform.machine()})"
    if platform.system() == "Darwin":
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            os_name = f"macOS {mac_ver} ({platform.machine()})"

    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(idx)
    elif device.type == "mps":
        device_name = f"{cpu_brand} (Apple Silicon MPS)"
    else:
        device_name = f"{cpu_brand} (CPU)"

    return DeviceInfo(
        device=device,
        device_type=device.type,
        device_name=device_name,
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        os_name=os_name,
        cpu_brand=cpu_brand,
        ram_gb=_detect_ram_gb(),
        mps_available=is_mps_available(),
        cuda_available=torch.cuda.is_available(),
    )
