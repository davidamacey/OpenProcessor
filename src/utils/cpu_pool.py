"""Per-process thread pool for per-image CPU work.

Decode, letterbox, PE preprocessing, blur scoring and crop JPEG encoding are
numpy, OpenCV and Pillow calls that release the GIL. Run directly in a
coroutine they hold the event-loop thread, so one worker cannot overlap two
images and a request waiting on the loop looks like a slow datastore call.
:func:`run_cpu` moves such a call to a small pool owned by the process, with
the caller's ``contextvars`` (the bound project, the request id) copied
across the hop.

The hop costs CPU of its own: every call that releases the GIL while the loop
thread wants it is a hand-over. Measured on 640 x 480 frames it added more
CPU than the work it moved (0.147 against 0.092 CPU-s per image), and on
12-24 MP photos it is what lets a worker use several cores. A call that
declares it touches less than ``OFFLOAD_MIN_BYTES`` of pixels therefore runs
in place: a few milliseconds on the loop are cheaper than the hop.
"""

from __future__ import annotations

import asyncio
import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from src.config.env import env_int
from src.config.project_context import run_in_executor_bound


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


DEFAULT_CPU_THREADS = 8
# Below this much pixel data (about 1.3 MP of RGB) a call runs in place.
OFFLOAD_MIN_BYTES = 4 * 1024 * 1024

_offload_always: ContextVar[bool] = ContextVar('op_cpu_offload_always', default=False)

# One pool per process id, so a forked child builds its own.
_executors: dict[int, ThreadPoolExecutor] = {}
_lock = threading.Lock()


def cpu_threads() -> int:
    """Threads in this process's CPU pool (``OP_CPU_POOL_THREADS``)."""
    return env_int('OP_CPU_POOL_THREADS', DEFAULT_CPU_THREADS, minimum=1)


def cpu_executor() -> ThreadPoolExecutor:
    """The process's CPU pool, created on first use."""
    pid = os.getpid()
    with _lock:
        if pid not in _executors:
            _executors[pid] = ThreadPoolExecutor(
                max_workers=cpu_threads(), thread_name_prefix='op-cpu-'
            )
        return _executors[pid]


def shutdown_cpu_executor() -> None:
    """Stop the pool at application shutdown (running calls finish first)."""
    with _lock:
        executor = _executors.pop(os.getpid(), None)
    if executor is not None:
        executor.shutdown(wait=True)


@contextmanager
def offload_always() -> Iterator[None]:
    """Inside this block (and the tasks started in it) every :func:`run_cpu` call goes to the
    pool whatever its ``nbytes``.

    For a pass whose own event-loop thread is the limit (the embed reprocess runs many small
    crops and frames side by side, #259) a hop costs less than a few milliseconds of in-place
    work times every image. Ingest keeps the in-place rule it was measured with.
    """
    token = _offload_always.set(True)
    try:
        yield
    finally:
        _offload_always.reset(token)


async def run_cpu[T](
    fn: Callable[..., T], /, *args: Any, nbytes: int | None = None, **kwargs: Any
) -> T:
    """Run ``fn(*args, **kwargs)`` on the CPU pool and await the result.

    ``nbytes`` is the pixel data the call touches. Under ``OFFLOAD_MIN_BYTES`` the call runs
    in place (see the module docstring) unless :func:`offload_always` is active; unknown
    (``None``) is offloaded.
    """
    call = functools.partial(fn, **kwargs) if kwargs else fn
    if nbytes is not None and nbytes < OFFLOAD_MIN_BYTES and not _offload_always.get():
        return call(*args)
    return await run_in_executor_bound(asyncio.get_running_loop(), cpu_executor(), call, *args)


__all__ = [
    'DEFAULT_CPU_THREADS',
    'OFFLOAD_MIN_BYTES',
    'cpu_executor',
    'cpu_threads',
    'offload_always',
    'run_cpu',
    'shutdown_cpu_executor',
]
