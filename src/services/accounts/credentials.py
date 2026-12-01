"""Credential lookups: the one module of the request path that reads other people's credential rows.

A sign-in, a session cookie or a key is looked up before anyone is known, so the lookup runs as
the system actor in a deployment-wide transaction (``op_actor_is_system()`` is what the account
tables' row-level policies require, INTERFACE section 3 and section 7). Nothing else of a
request runs as the system. Every function takes the reason its transaction names in the log.
"""

from __future__ import annotations

import hashlib
import logging
import re
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.db.repos import accounts
from src.db.session import async_session_factory, bind_user_actor, deployment_tx, system_actor
from src.domain.access import LAST_SEEN_WRITE_EVERY
from src.services.accounts import AccountRefusalError, sessions


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.account_records import KeyRecord, SessionRecord, UserRecord

logger = logging.getLogger(__name__)

_BEST_EFFORT_ERRORS = (SQLAlchemyError, OSError)
"""What a throttled write may fail with (a read-only database in maintenance mode, a busy pool): logged,
never raised."""


@asynccontextmanager
async def credential_tx(reason: str) -> AsyncIterator[AsyncSession]:
    """A session in a deployment-wide transaction under the system actor; commits on a clean exit."""
    async with async_session_factory()() as session:
        with system_actor(f'accounts: {reason}'):
            async with deployment_tx(session, reason):
                yield session


@asynccontextmanager
async def person_tx(user_key: int, reason: str) -> AsyncIterator[AsyncSession]:
    """A session in a deployment-wide transaction that acts as the person ``user_key`` (never the system):
    the account tables' policies then show that person's own rows and nothing else, whatever the statement
    filters. For a person's own keys, passkeys and sessions; a lookup before anyone is known, and the admin,
    use :func:`credential_tx`."""
    async with async_session_factory()() as session:
        with bind_user_actor(user_key):
            async with deployment_tx(session, reason):
                yield session


# --- lookups of the credentials a request carries -------------------------------------------

KEY_PATTERN = re.compile(r'^op_([a-z0-9]{8})_([0-9a-f]{64})$')
"""``op_<prefix>_<secret>``: an 8-character prefix of ``[a-z0-9]`` and a 64-digit hex secret, so the split
is by fixed length and never ambiguous (the secret of ``token_urlsafe`` could hold ``_``)."""


def parse_api_key(raw: str) -> str | None:
    """The secret part of a well-formed key, else ``None``."""
    found = KEY_PATTERN.match(raw)
    return None if found is None else found.group(2)


def key_digest(secret: str) -> bytes:
    """What ``api_keys.secret_sha256`` holds: the SHA-256 of the secret part."""
    return hashlib.sha256(secret.encode()).digest()


async def lookup_session(token: str) -> SessionRecord | None:
    """The session of a cookie token (statement A1) with its person."""
    async with credential_tx('session lookup') as session:
        return await accounts.session_by_token(session, sessions.token_digest(token))


async def lookup_key(secret: str) -> KeyRecord | None:
    """The key of a secret (statement A2) with its person, if it has one."""
    async with credential_tx('key lookup') as session:
        return await accounts.key_by_secret(session, key_digest(secret))


async def owner_is_pending() -> bool:
    """Whether the install owner has not set up yet (a request with no credential then needs setup)."""
    async with credential_tx('owner state') as session:
        return await accounts.owner_state(session) == 'pending'


async def load_self(user_key: int) -> tuple[UserRecord, int]:
    """A signed-in person's own row and how many passkeys they hold."""
    async with credential_tx('own account') as session:
        user = await accounts.user_by_key(session, user_key)
        if user is None:
            raise AccountRefusalError(401, 'session_expired', clear_cookie=True)
        return user, await accounts.count_passkeys(session, user_key)


async def touch_session(record: SessionRecord, now: dt.datetime) -> None:
    """Move ``last_seen_at`` and the idle expiry forward, at most every 5 minutes; best effort.

    A failed write (maintenance mode, a busy pool) is logged without the token and never turns a valid
    request into an error (chapter 13 finding F18). The condition of the update is the throttle, so two
    processes never both write."""
    if not sessions.last_seen_due(record, now):
        return
    try:
        async with credential_tx('session touch') as session:
            await accounts.touch_session(
                session,
                record.session_key,
                now=now,
                older_than=now - LAST_SEEN_WRITE_EVERY,
                idle_expires_at=sessions.idle_deadline(now, record.expires_at),
            )
    except _BEST_EFFORT_ERRORS as exc:
        logger.warning('session_touch_failed error=%s', type(exc).__name__)


async def touch_key(record: KeyRecord, now: dt.datetime) -> None:
    """Move a key's ``last_used_at`` forward, at most every 5 minutes; best effort."""
    if record.last_used_at is not None and now - record.last_used_at < LAST_SEEN_WRITE_EVERY:
        return
    try:
        async with credential_tx('key touch') as session:
            await accounts.touch_key(
                session, record.key_key, now=now, older_than=now - LAST_SEEN_WRITE_EVERY
            )
    except _BEST_EFFORT_ERRORS as exc:
        logger.warning('key_touch_failed error=%s', type(exc).__name__)
