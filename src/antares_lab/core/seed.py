"""Deterministic RNG seeding utilities across Python, NumPy, and PyTorch backends."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from antares_lab.core.device import is_mps_available


def seed_everything(seed: int = 42, deterministic_cudnn: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (CPU, CUDA, MPS) for reproducible experiments."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, received {seed}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_cudnn:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    if is_mps_available() and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
