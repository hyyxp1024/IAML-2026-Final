"""Reproducibility helpers: global seeding and runtime hardware inspection."""

from __future__ import annotations

import os
import platform
import random
from typing import Any

import numpy as np
import torch

from shared.amp_utils import is_native_bf16_supported


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fix Python, NumPy, and PyTorch random seeds.

    Args:
        seed: Global random seed.
        deterministic: If True, forces deterministic cuDNN kernels (slower).
            If False, keeps cuDNN benchmark enabled for faster GPU training while
            seeding all RNG streams.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initialization."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = 42) -> torch.Generator:
    """Create a seeded PyTorch RNG generator for DataLoaders."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def get_system_info() -> dict[str, Any]:
    """Collect reproducible software and hardware metadata."""
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_mb": round(props.total_memory / (1024**2), 2),
                "gpu_compute_capability": f"{props.major}.{props.minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "bf16_native_supported": bool(is_native_bf16_supported()),
            }
        )
    return info
