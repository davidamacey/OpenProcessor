"""What a segmenter that loads its model when it is needed says, and the wait for it.

``GET /health`` of such a segmenter says ``loaded: false`` while its model is not on the card: ``idle``
(a call loads it) is ready, ``waiting_for_memory`` (its last load found no room) is busy, and neither
is down. A 503 that names a ``Retry-After`` means "come again" and is never an outage.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import httpx

SEGMENTER_WAITING = 'The segmenter is waiting for memory on the graphics card.'

#: The longest one call goes on asking a segmenter that keeps saying "come again".
BUSY_WAIT_LIMIT_S = 180.0
_DEFAULT_RETRY_AFTER_S = 5
_MAX_RETRY_AFTER_S = 30

_now = time.monotonic
_sleep = asyncio.sleep


def health_status(body: dict[str, Any]) -> str:
    """``'ready'``, ``'busy'`` or ``'unavailable'`` for a ``GET /health`` body."""
    word = body.get('status')
    if body.get('loaded') or word == 'idle' or (word == 'loading' and body.get('on_demand')):
        return 'ready'
    if word == 'waiting_for_memory':
        return 'busy'
    return 'unavailable'


def takes_work(status: str) -> bool:
    """Whether a segmenter in ``status`` is there for a profile or a set that needs it."""
    return status in ('ready', 'busy')


def retry_after_s(response: httpx.Response) -> int | None:
    """The seconds a busy answer asks to be left, or ``None`` when ``response`` is not one: a 503
    without ``Retry-After`` is an outage."""
    value = response.headers.get('Retry-After')
    if response.status_code != 503 or value is None:
        return None
    try:
        seconds = int(value)
    except ValueError:
        seconds = _DEFAULT_RETRY_AFTER_S
    return min(max(seconds, 1), _MAX_RETRY_AFTER_S)


async def post_until_not_busy(
    send: Callable[[], Awaitable[httpx.Response]],
    *,
    now: Callable[[], float] | None = None,
) -> httpx.Response:
    """``send``, again while the answer is busy. No new try starts after
    :data:`BUSY_WAIT_LIMIT_S`: the last busy answer is then the one returned."""
    clock = now or _now
    ends = clock() + BUSY_WAIT_LIMIT_S
    while True:
        response = await send()
        wait = retry_after_s(response)
        if wait is None or clock() + wait > ends:
            return response
        await _sleep(wait)


__all__ = [
    'BUSY_WAIT_LIMIT_S',
    'SEGMENTER_WAITING',
    'health_status',
    'post_until_not_busy',
    'retry_after_s',
    'takes_work',
]
