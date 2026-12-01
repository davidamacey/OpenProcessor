"""The one bound on password hashing in a process (chapter 13 finding F4; chapter 15's link passwords reuse it).

The default Argon2id profile holds 64 MiB for the length of a hash, so unbounded threads would hold
gigabytes: a hash or a verify runs in a worker thread under one :class:`anyio.CapacityLimiter` of
``HASH_CONCURRENCY`` slots, and a call that waits longer than ``HASH_WAIT_SECONDS`` for a slot is
refused with 503 ``sign_in_busy`` and a ``Retry-After``; nothing is hashed then.

anyio: https://anyio.readthedocs.io/en/stable/threads.html (``to_thread.run_sync``,
``CapacityLimiter``) and https://anyio.readthedocs.io/en/stable/cancellation.html (``move_on_after``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, TypeVar

import anyio
import anyio.to_thread

from src.domain.access import HASH_CONCURRENCY, HASH_WAIT_SECONDS
from src.services.accounts import AccountRefusalError


if TYPE_CHECKING:
    from collections.abc import Callable

T = TypeVar('T')

BUSY_RETRY_AFTER: Final = 2


class _Slots:
    """The limiter, made on first use in the running loop (an anyio limiter belongs to one loop)."""

    limiter: anyio.CapacityLimiter | None = None


def hash_limiter() -> anyio.CapacityLimiter:
    """The per-process limit on password hashes in flight."""
    if _Slots.limiter is None:
        _Slots.limiter = anyio.CapacityLimiter(HASH_CONCURRENCY)
    return _Slots.limiter


async def run_hashing[T](func: Callable[..., T], *args: object) -> T:
    """Run ``func(*args)`` in a worker thread holding one slot of :func:`hash_limiter`.

    Waits for a slot at most ``HASH_WAIT_SECONDS`` (read when called); then 503 ``sign_in_busy``.
    """
    limiter = hash_limiter()
    with anyio.move_on_after(HASH_WAIT_SECONDS) as waited:
        await limiter.acquire()
    if waited.cancelled_caught:
        raise AccountRefusalError(503, 'sign_in_busy', retry_after=BUSY_RETRY_AFTER)
    try:
        return await anyio.to_thread.run_sync(func, *args)
    finally:
        limiter.release()
