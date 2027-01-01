"""Hardware-aware AMP precision and CPU concurrency utilities.

Prevents PyTorch 2.3+ from silently selecting slow software-emulated BF16 on
pre-Ampere GPUs such as NVIDIA Tesla T4 (Turing, compute capability 7.5),
ensuring T4 runs on native FP16 Tensor Cores with GradScaler instead.
"""

from __future__ import annotations

import os
import torch


def is_native_bf16_supported() -> bool:
    """Return True only when the active GPU supports hardware-native BF16.

    On PyTorch 2.3+, `torch.cuda.is_bf16_supported()` defaults to
    `including_emulation=True`, which returns True on Turing GPUs (e.g., Colab
    Tesla T4, sm_75) and falls back to slow emulated BF16 instead of FP16 Tensor
    Cores. Requiring compute capability >= 8.0 (Ampere+) or ROCm avoids this trap.
    """
    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None):
        return True
    try:
        major, _ = torch.cuda.get_device_capability()
        if major < 8:
            return False
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def get_amp_config(device: torch.device, use_amp: bool = True) -> tuple[bool, torch.dtype | None, bool]:
    """Return (amp_enabled, amp_dtype, need_grad_scaler) for the target device.

    - Ampere+ CUDA (sm_80+): (True, torch.bfloat16, False)
    - Turing/Volta/Pascal CUDA (e.g. T4 sm_75): (True, torch.float16, True)
    - CPU / disabled: (False, None, False)
    """
    if not use_amp or device.type != "cuda":
        return False, None, False
    if is_native_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def default_num_workers(cap: int = 4) -> int:
    """Choose a safe DataLoader worker count adapted to host CPU cores (e.g. 2 on Colab)."""
    cpu = os.cpu_count() or 2
    return max(1, min(cap, cpu))


def default_ort_threads(cap: int = 4) -> int:
    """Choose ONNX Runtime CPU intra-op threads matching available vCPUs."""
    cpu = os.cpu_count() or 2
    return max(1, min(cap, cpu))
