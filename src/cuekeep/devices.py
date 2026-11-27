"""Device helpers: the only place that calls torch.cuda timing and memory functions with a device.

The GPU server has CUDA, but some code runs there on CPU (the tiny-model tests, `device=cpu` dry runs),
and the laptop has no CUDA at all. Passing a CPU device to `torch.cuda.synchronize` or to the memory
counters raises ("Expected a cuda device, but got: cpu"). So everything that measures time or memory
asks `cuda_device()` first, and these helpers do nothing when there is no CUDA device to measure.
tests/test_devices.py fakes a CUDA machine to check this on the laptop, and fails if code elsewhere calls
those torch.cuda functions with a device directly.
"""
from __future__ import annotations

from typing import Optional, Union

import torch

DeviceLike = Union[None, str, int, torch.device]


def best_device() -> str:
    """"cuda" when a GPU is available, else "cpu"."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def cuda_device(device: DeviceLike = None) -> Optional[torch.device]:
    """The CUDA device to measure on, or None when there is nothing on CUDA to measure.

    None means the current CUDA device. A CPU or MPS device, or a machine without CUDA, gives None.
    """
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.device("cuda")
    if isinstance(device, int):
        return torch.device("cuda", device)
    d = torch.device(device)
    return d if d.type == "cuda" else None


def synchronize(device: DeviceLike = None) -> None:
    """Wait for queued work on `device` (CUDA or MPS). Does nothing on CPU."""
    if device is not None and not isinstance(device, int) and torch.device(device).type == "mps":
        torch.mps.synchronize()
        return
    d = cuda_device(device)
    if d is not None:
        torch.cuda.synchronize(d)


def reset_peak_memory(device: DeviceLike = None) -> None:
    d = cuda_device(device)
    if d is not None:
        torch.cuda.reset_peak_memory_stats(d)


def peak_memory_bytes(device: DeviceLike = None) -> Optional[int]:
    """Peak CUDA allocation since the last reset; None when there is no CUDA device to measure."""
    d = cuda_device(device)
    return None if d is None else int(torch.cuda.max_memory_allocated(d))


def allocated_memory_bytes(device: DeviceLike = None) -> Optional[int]:
    d = cuda_device(device)
    return None if d is None else int(torch.cuda.memory_allocated(d))
