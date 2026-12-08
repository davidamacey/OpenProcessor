"""Rate limits on sign-in and its neighbours, counted across every API process on the Valkey server.

``limits`` 5.8.0 (https://limits.readthedocs.io/en/stable/async.html): the moving-window strategy on
``async+redis://`` with redis-py (``implementation='redispy'``; the ``limits[redis]`` extra is never
installed, it caps ``redis<8``), keys under ``op:rl:``. The strings are the constants of
``src.domain.access.RATE_LIMITS``; a string with two windows (``5/minute;20/hour``) is two items and a
hit counts against both. Over a limit the answer is 429 ``too_many_attempts`` with ``Retry-After`` and
one ``rate_limited`` audit row per limit and key a minute (a flood must not become an audit flood); a
limiter that cannot be reached is 503 ``rate_limiter_unavailable`` (``wrap_exceptions=True`` turns every
storage error into ``limits.errors.StorageError``). Valkey runs with ``noeviction``: a full broker makes
the limiter fail and the route closed.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from typing import TYPE_CHECKING, Final, cast

from limits import RateLimitItem, parse, parse_many
from limits.aio.strategies import MovingWindowRateLimiter
from limits.errors import StorageError
from limits.storage import storage_from_string

from src.config.queue import QueueSettings
from src.domain.access import RATE_LIMIT_KEY_PREFIX, RATE_LIMITS
from src.services.accounts import AccountRefusalError, audit


if TYPE_CHECKING:
    from limits.aio.storage import Storage

logger = logging.getLogger(__name__)

SOCKET_TIMEOUT: Final = 0.5
AUDIT_ONCE_PER: Final = '1/minute'
MIN_RETRY_AFTER: Final = 1


class _Process:
    """The limiter of this process, made on first use (its connection pool belongs to the running loop)."""

    limiter: MovingWindowRateLimiter | None = None


def _build_storage() -> Storage:
    url = 'async+' + QueueSettings.from_env().broker_url
    storage = storage_from_string(
        url,
        implementation='redispy',
        key_prefix=RATE_LIMIT_KEY_PREFIX,
        wrap_exceptions=True,
        socket_connect_timeout=SOCKET_TIMEOUT,
        socket_timeout=SOCKET_TIMEOUT,
    )
    return cast('Storage', storage)  # an async+ URI gives an async storage


def _limiter() -> MovingWindowRateLimiter:
    if _Process.limiter is None:
        _Process.limiter = MovingWindowRateLimiter(_build_storage())
    return _Process.limiter


def account_key(email: str) -> str:
    """The limiter's key for a submitted email: a digest of its normal form, so the address of a
    person is never a key in Valkey, and the same whether or not an account has it."""
    return hashlib.sha256(email.strip().casefold().encode()).hexdigest()[:32]


def address_key(address: str | None) -> str:
    return address or 'unknown'


def _items(name: str) -> list[RateLimitItem]:
    return parse_many(RATE_LIMITS[name])


def _unavailable(exc: StorageError) -> AccountRefusalError:
    logger.error('rate limiter unreachable: %s', type(exc.__cause__ or exc).__name__)
    return AccountRefusalError(503, 'rate_limiter_unavailable', retry_after=MIN_RETRY_AFTER)


async def _retry_after(items: list[RateLimitItem], identifiers: tuple[str, ...]) -> int:
    limiter = _limiter()
    waits = []
    for item in items:
        if not await limiter.test(item, *identifiers):
            stats = await limiter.get_window_stats(item, *identifiers)
            waits.append(math.ceil(stats.reset_time - time.time()))
    return max([MIN_RETRY_AFTER, *waits])


async def _refuse(name: str, identifiers: tuple[str, ...], context: audit.AuditContext) -> None:
    """Answer 429 and write the audit row (once a minute per limit and key)."""
    items = _items(name)
    retry = await _retry_after(items, identifiers)
    first = await _limiter().hit(parse(AUDIT_ONCE_PER), 'audit', name, *identifiers)
    if first:
        await audit.record('rate_limited', 'refused', context, detail={'limit': name})
    raise AccountRefusalError(429, 'too_many_attempts', retry_after=retry)


async def ensure_room(name: str, *identifiers: str, context: audit.AuditContext) -> None:
    """Refuse (429) when a hit would pass a limit now; nothing is counted. A route calls this before
    the work and :func:`record_failure` after a failure, so only failures count."""
    try:
        limiter = _limiter()
        if all([await limiter.test(item, *identifiers) for item in _items(name)]):
            return
        await _refuse(name, identifiers, context)
    except StorageError as exc:
        raise _unavailable(exc) from None


async def count(name: str, *identifiers: str, context: audit.AuditContext) -> None:
    """Count one attempt and refuse (429) when it passes a limit."""
    try:
        limiter = _limiter()
        results = [await limiter.hit(item, *identifiers) for item in _items(name)]
        if not all(results):
            await _refuse(name, identifiers, context)
    except StorageError as exc:
        raise _unavailable(exc) from None


async def record_failure(name: str, *identifiers: str) -> None:
    """Count one failed attempt (the answer is the caller's own: this never refuses)."""
    try:
        limiter = _limiter()
        for item in _items(name):
            await limiter.hit(item, *identifiers)
    except StorageError as exc:
        raise _unavailable(exc) from None


async def clear(name: str, *identifiers: str) -> None:
    """Forget the count (a good sign-in clears the failures of its account)."""
    try:
        limiter = _limiter()
        for item in _items(name):
            await limiter.clear(item, *identifiers)
    except StorageError as exc:
        raise _unavailable(exc) from None
