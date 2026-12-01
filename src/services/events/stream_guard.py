"""An open event stream outlives the request that opened it, so its credential is checked again (finding F12).

A stream is authenticated once, when it opens. A person whose session is revoked, expires or whose account is
disabled would keep receiving events until they closed the tab. :class:`StreamGuard` asks, at most every
:data:`HEARTBEAT_SECONDS`, whether the credential the stream opened with still stands (statement A1 for a
cookie session, A2 for a key, through :mod:`src.services.accounts.credentials`, with no write). When it does
not, or the answer cannot be read, the stream ends; the browser reconnects, meets the sign-in refusal and stops.

A stream with no credential to ask about (a test app whose sign-in is replaced) has no guard: a real request
of a signed-in route always carries a cookie or a key, because ``authenticate`` refuses one that carries
neither before any stream opens.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import SQLAlchemyError

from src.services.accounts import AccountRefusalError, credentials, sessions


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS: Final = 30.0
"""The longest a stream runs without asking whether its credential still stands."""


@dataclass
class StreamGuard:
    """Remembers when the credential was last confirmed. ``clock`` is injectable for a test."""

    stands: Callable[[], Awaitable[bool]]
    interval: float = HEARTBEAT_SECONDS
    clock: Callable[[], float] = time.monotonic
    _next_check: float = field(init=False)

    def __post_init__(self) -> None:
        self._next_check = self.clock() + self.interval

    async def holds(self) -> bool:
        """``True`` while the credential stands. Asks at most once per ``interval``; between asks it
        answers ``True`` without a statement."""
        now = self.clock()
        if now < self._next_check:
            return True
        self._next_check = now + self.interval
        return await self.stands()


def guard_for(session_token: str | None, authorization: str | None) -> StreamGuard | None:
    """The guard of the credential a request carried, or ``None`` when it carried none."""
    secret = None if authorization is None else _bearer_secret(authorization)
    if secret is not None:
        return StreamGuard(lambda: _key_stands(secret))
    if session_token is not None:
        return StreamGuard(lambda: _session_stands(session_token))
    return None


def _bearer_secret(authorization: str) -> str | None:
    scheme, _, value = authorization.partition(' ')
    return credentials.parse_api_key(value.strip()) if scheme.lower() == 'bearer' else None


async def _session_stands(token: str) -> bool:
    try:
        record = await credentials.lookup_session(token)
    except (SQLAlchemyError, OSError) as exc:
        logger.warning('stream_guard_unreadable error=%s', type(exc).__name__)
        return False
    if record is None:
        return False
    try:
        sessions.refuse_if_ended(record, sessions.utc_now())
    except AccountRefusalError:
        return False
    return True


async def _key_stands(secret: str) -> bool:
    try:
        record = await credentials.lookup_key(secret)
    except (SQLAlchemyError, OSError) as exc:
        logger.warning('stream_guard_unreadable error=%s', type(exc).__name__)
        return False
    if record is None or record.revoked_at is not None:
        return False
    if record.expires_at is not None and sessions.utc_now() >= record.expires_at:
        return False
    return record.kind == 'service' or record.state == 'active'
