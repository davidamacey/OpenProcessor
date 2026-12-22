"""Memory this process holds on the engine's card, so that a card of any size is full enough to refuse a load.

The engine grants a load only when the device's free memory holds it beside the reserve
(``engine/crates/gpu_runtime/src/governor.rs``, ``cuMemGetInfo``), so what another process allocates counts.

The CUDA driver API through ``ctypes`` (the test venv has no CUDA package). Functions used, from the CUDA Driver
API reference:

- "Initialization" and "Device Management" (https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html):
  ``cuInit``, ``cuDeviceGetCount``, ``cuDeviceGet``, ``cuDeviceGetUuid``. The card is found by its UUID: an index
  means nothing outside the container that counted it.
- "Primary Context Management" (https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PRIMARY__CTX.html):
  ``cuDevicePrimaryCtxRetain``, ``cuDevicePrimaryCtxRelease``; and ``cuCtxSetCurrent`` ("Context Management").
- "Memory Management" (https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html): ``cuMemGetInfo``,
  ``cuMemAlloc``, ``cuMemFree``.

``cuda.h`` maps some of these names to a ``_v2`` symbol; the symbols below are the ones it maps to.
"""

from __future__ import annotations

import ctypes
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterator


def ballast_bytes(*, free: int, reserve: int, first: int, second: int) -> int:
    """What to hold so that a second model is refused beside the first and fits once the first is unloaded.

    ``free`` is the device's free memory with the first model loaded, ``reserve`` what the engine keeps free at
    every load, ``first`` and ``second`` the bytes the engine lists for the two models. Half of the second model
    is left above the reserve; 0 when the card has no more than that already.

    Raises:
        ValueError: a model has no listed size, or unloading the first would not make room for the second.
    """
    if min(first, second) <= 0:
        raise ValueError(f'a model without a listed size: first {first}, second {second}')
    left = second // 2
    if left + first < second:
        raise ValueError(
            f'unloading the first model ({first} bytes) does not make room for the second ({second})'
        )
    return max(0, free - reserve - left)


class Ballast:
    """Allocations on one card, made on the thread that opened it."""

    def __init__(self, cuda: ctypes.CDLL) -> None:
        self._cuda = cuda
        self._held: list[ctypes.c_uint64] = []

    def free_bytes(self) -> int:
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        _call(self._cuda, 'cuMemGetInfo_v2', ctypes.byref(free), ctypes.byref(total))
        return free.value

    def hold(self, size: int) -> None:
        """Allocate ``size`` bytes; nothing for 0, which ``cuMemAlloc`` refuses."""
        if size == 0:
            return
        pointer = ctypes.c_uint64()
        _call(self._cuda, 'cuMemAlloc_v2', ctypes.byref(pointer), ctypes.c_size_t(size))
        self._held.append(pointer)

    def release(self) -> None:
        while self._held:
            _call(self._cuda, 'cuMemFree_v2', self._held.pop())


@contextmanager
def on_card(gpu_uuid: str) -> Iterator[Ballast]:
    """A ballast on the card NVML names ``gpu_uuid``; everything it holds is freed at the end."""
    cuda = ctypes.CDLL('libcuda.so.1')
    _call(cuda, 'cuInit', ctypes.c_uint(0))
    device = _device(cuda, gpu_uuid)
    context = ctypes.c_void_p()
    _call(cuda, 'cuDevicePrimaryCtxRetain', ctypes.byref(context), device)
    try:
        _call(cuda, 'cuCtxSetCurrent', context)
        ballast = Ballast(cuda)
        try:
            yield ballast
        finally:
            ballast.release()
    finally:
        _call(cuda, 'cuCtxSetCurrent', ctypes.c_void_p())
        _call(cuda, 'cuDevicePrimaryCtxRelease_v2', device)


def _device(cuda: ctypes.CDLL, gpu_uuid: str) -> ctypes.c_int:
    count = ctypes.c_int()
    _call(cuda, 'cuDeviceGetCount', ctypes.byref(count))
    seen = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        _call(cuda, 'cuDeviceGet', ctypes.byref(device), ctypes.c_int(ordinal))
        raw = (ctypes.c_ubyte * 16)()
        _call(cuda, 'cuDeviceGetUuid_v2', ctypes.byref(raw), device)
        name = f'GPU-{uuid.UUID(bytes=bytes(raw))}'
        if name == gpu_uuid:
            return device
        seen.append(name)
    raise LookupError(
        f"the engine's card {gpu_uuid} is not visible to this process, which sees {seen}"
    )


def _call(cuda: ctypes.CDLL, name: str, *args: Any) -> None:
    status = getattr(cuda, name)(*args)
    if status != 0:
        raise RuntimeError(f'{name}: CUDA error {status}')
