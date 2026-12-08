"""Credential lookups: the one module of the request path that reads other people's credential rows.

A sign-in, a session cookie or a key is looked up before anyone is known, so the lookup runs as
the system actor in a deployment-wide transaction (``op_actor_is_system()`` is what the account
tables' row-level policies require, INTERFACE section 3 and section 7). Nothing else of a
request runs as the system. Every function takes the reason its transaction names in the log.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Final

from cachetools import TTLCache
from sqlalchemy.exc import SQLAlchemyError

from src.db.repos import accounts
from src.db.repos.deployment_counters import ACCOUNTS_COUNTER
from src.db.session import async_session_factory, bind_user_actor, deployment_tx, system_actor
from src.domain.access import LAST_SEEN_WRITE_EVERY
from src.domain.api_key_secrets import secret_digest
from src.services.accounts import AccountRefusalError, sessions
from src.services.projects.counter_watch import get_counter_watch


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


def bearer_secret(authorization: str) -> str | None:
    """The secret of an ``Authorization: Bearer op_<prefix>_<secret>`` header, else ``None`` (the scheme is
    case-insensitive, RFC 9110 section 11.1)."""
    scheme, _, value = authorization.partition(' ')
    return parse_api_key(value.strip()) if scheme.lower() == 'bearer' else None


def key_is_live(record: KeyRecord, now: dt.datetime) -> bool:
    """Statement A2's rule of the key itself: unrevoked and unexpired. Its person's state is the caller's
    to judge (a service key has none)."""
    return record.revoked_at is None and (record.expires_at is None or now < record.expires_at)


async def lookup_session(token: str) -> SessionRecord | None:
    """The session of a cookie token (statement A1) with its person."""
    async with credential_tx('session lookup') as session:
        return await accounts.session_by_token(session, sessions.token_digest(token))


KEY_CACHE_TTL_S: Final = 300.0
"""The longest a found key stays in the process cache. The revision decides in practice (see
:func:`lookup_key`); this bounds an entry whose change somehow skipped the bump."""

_KEY_CACHE: TTLCache[tuple[bytes, int], KeyRecord] = TTLCache(maxsize=2048, ttl=KEY_CACHE_TTL_S)


async def lookup_key(secret: str) -> KeyRecord | None:
    """The key of a secret (statement A2) with its person, if it has one.

    A key found is kept per process under the ``accounts`` revision (``deployment_counters``): every write
    that revokes a key or changes its person's state or role bumps that counter in its own transaction, and
    the process reads the counter at most once a second, so a revoked key stops working everywhere within
    about a second (:mod:`src.services.projects.counter_watch`). A key that is not found is never kept (a
    new key works at once), and a revision that cannot be read (the database is unreachable) serves nothing
    from the cache: the lookup goes to the database, and fails with it."""
    digest = secret_digest(secret)
    revision = await get_counter_watch().revision(ACCOUNTS_COUNTER)
    if revision is not None and (kept := _KEY_CACHE.get((digest, revision))) is not None:
        return kept
    async with credential_tx('key lookup') as session:
        record = await accounts.key_by_secret(session, digest)
    if record is not None and revision is not None:
        _KEY_CACHE[(digest, revision)] = record
    return record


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
    _remember_touch(record.key_key, now)


def _remember_touch(key_key: int, now: dt.datetime) -> None:
    """Carry ``last_used_at`` into the cached records of the key, so the throttle above holds for a cached
    record and a request does not ask the database to touch the key again."""
    for cache_key, kept in list(_KEY_CACHE.items()):
        if kept.key_key == key_key:
            _KEY_CACHE[cache_key] = dataclasses.replace(kept, last_used_at=now)
