"""The statements of a phone pairing: a connect code made on the signed-in computer, claimed by the phone, approved
or turned away on the computer, then polled for the key (RFC 8628 shape; ``0064_phone_pairing``).

A pairing is a row of ``phone_connect_codes`` with ``pairing_id`` set. Every function takes a session already inside
a transaction and never commits; each statement is a module constant so the plan test reads the very text the code
sends. The phone finds a row by the SHA-256 of its code (the primary key); the computer by its public
``pairing_id`` (``uq_phone_connect_codes_pairing_id``) and only its own (``user_key``). Every statement but the insert
names ``pairing_id IS NOT NULL`` so a code of the browser path is never read as a pairing.

* ``INSERT_SQL``: a new, empty pairing.
* ``PREVIEW_SQL``: what the phone shows before it claims: the account's name and the library's, by the code's primary
  key and the primary keys of ``users`` and ``projects``.
* ``CLAIM_SQL``: the one claim of an open pairing, atomic (the second claimant updates no row).
* ``STATUS_SQL``: the computer's poll.
* ``APPROVE_SQL`` and ``DENY_SQL``: the one verdict on a claimed, live pairing.
* ``LOCK_SQL``: the phone's poll, row-locked like the browser path's ``LOCK_SQL`` (PostgreSQL 18, "The Locking
  Clause", https://www.postgresql.org/docs/18/sql-select.html#SQL-FOR-UPDATE-SHARE); ``POLLED_SQL`` stamps the poll
  and ``phone_connect.USE_SQL`` spends the row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

INSERT_SQL: Final = text(
    'INSERT INTO phone_connect_codes (code_sha256, user_key, project_id, pairing_id, expires_at) '
    'VALUES (:digest, :user, :project, :pairing, :expires_at)'
)
PREVIEW_SQL: Final = text(
    "SELECT COALESCE(NULLIF(u.display_name, ''), u.email, '') AS account, p.display_name AS library, "
    'p.slug FROM phone_connect_codes c JOIN users u ON u.user_key = c.user_key '
    'JOIN projects p ON p.id = c.project_id '
    'WHERE c.code_sha256 = :digest AND c.pairing_id IS NOT NULL AND c.claimed_at IS NULL '
    'AND c.used_at IS NULL AND c.expires_at > :now'
)
CLAIM_SQL: Final = text(
    'UPDATE phone_connect_codes SET device_name = :device_name, platform = :platform, '
    'challenge = :challenge, claimed_at = :now '
    'WHERE code_sha256 = :digest AND pairing_id IS NOT NULL AND claimed_at IS NULL '
    'AND used_at IS NULL AND expires_at > :now RETURNING pairing_id'
)
STATUS_SQL: Final = text(
    'SELECT device_name, platform, claimed_at, approved_at, denied_at, used_at, expires_at '
    'FROM phone_connect_codes WHERE pairing_id = :pairing AND user_key = :user'
)
APPROVE_SQL: Final = text(
    'UPDATE phone_connect_codes SET approved_at = :now '
    'WHERE pairing_id = :pairing AND user_key = :user AND claimed_at IS NOT NULL '
    'AND approved_at IS NULL AND denied_at IS NULL AND used_at IS NULL AND expires_at > :now '
    'RETURNING device_name, project_id'
)
DENY_SQL: Final = text(
    'UPDATE phone_connect_codes SET denied_at = :now '
    'WHERE pairing_id = :pairing AND user_key = :user AND claimed_at IS NOT NULL '
    'AND approved_at IS NULL AND denied_at IS NULL AND used_at IS NULL AND expires_at > :now '
    'RETURNING device_name, project_id'
)
LOCK_SQL: Final = text(
    'SELECT user_key, device_name, challenge, approved_at, denied_at, polled_at, expires_at '
    'FROM phone_connect_codes WHERE code_sha256 = :digest AND pairing_id IS NOT NULL '
    'AND claimed_at IS NOT NULL AND used_at IS NULL FOR UPDATE'
)
POLLED_SQL: Final = text(
    'UPDATE phone_connect_codes SET polled_at = :now WHERE code_sha256 = :digest'
)


@dataclass(frozen=True, slots=True)
class Preview:
    account: str
    library: str
    slug: str


@dataclass(frozen=True, slots=True)
class Status:
    device_name: str | None
    platform: str | None
    claimed_at: dt.datetime | None
    approved_at: dt.datetime | None
    denied_at: dt.datetime | None
    used_at: dt.datetime | None
    expires_at: dt.datetime


@dataclass(frozen=True, slots=True)
class Verdict:
    device_name: str
    project_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class Claimed:
    """A claimed, unspent pairing the phone polls; ``challenge`` is the one it claimed with."""

    user_key: int
    device_name: str
    challenge: str
    approved_at: dt.datetime | None
    denied_at: dt.datetime | None
    polled_at: dt.datetime | None
    expires_at: dt.datetime


async def insert_pairing(
    session: AsyncSession,
    *,
    digest: bytes,
    user_key: int,
    project: uuid.UUID,
    pairing: uuid.UUID,
    expires_at: dt.datetime,
) -> None:
    await session.execute(
        INSERT_SQL,
        {
            'digest': digest,
            'user': user_key,
            'project': project,
            'pairing': pairing,
            'expires_at': expires_at,
        },
    )


async def preview(session: AsyncSession, digest: bytes, now: dt.datetime) -> Preview | None:
    row = (await session.execute(PREVIEW_SQL, {'digest': digest, 'now': now})).one_or_none()
    return None if row is None else Preview(row.account, row.library, row.slug)


async def claim(
    session: AsyncSession,
    digest: bytes,
    *,
    device_name: str,
    platform: str,
    challenge: str,
    now: dt.datetime,
) -> bool:
    """Claim an open, live pairing; ``False`` when there is none (unknown, claimed, spent or expired)."""
    found = await session.execute(
        CLAIM_SQL,
        {
            'digest': digest,
            'device_name': device_name,
            'platform': platform,
            'challenge': challenge,
            'now': now,
        },
    )
    return found.one_or_none() is not None


async def status(session: AsyncSession, pairing: uuid.UUID, user_key: int) -> Status | None:
    row = (await session.execute(STATUS_SQL, {'pairing': pairing, 'user': user_key})).one_or_none()
    if row is None:
        return None
    return Status(
        row.device_name,
        row.platform,
        row.claimed_at,
        row.approved_at,
        row.denied_at,
        row.used_at,
        row.expires_at,
    )


async def decide(
    session: AsyncSession, pairing: uuid.UUID, user_key: int, *, approve: bool, now: dt.datetime
) -> Verdict | None:
    """Write the one verdict; ``None`` when the pairing is not claimed, live and undecided."""
    statement = APPROVE_SQL if approve else DENY_SQL
    found = await session.execute(statement, {'pairing': pairing, 'user': user_key, 'now': now})
    row = found.one_or_none()
    return None if row is None else Verdict(row.device_name, row.project_id)


async def lock_claimed(session: AsyncSession, digest: bytes) -> Claimed | None:
    row = (await session.execute(LOCK_SQL, {'digest': digest})).one_or_none()
    if row is None:
        return None
    return Claimed(
        int(row.user_key),
        row.device_name,
        row.challenge,
        row.approved_at,
        row.denied_at,
        row.polled_at,
        row.expires_at,
    )


async def mark_polled(session: AsyncSession, digest: bytes, now: dt.datetime) -> None:
    await session.execute(POLLED_SQL, {'digest': digest, 'now': now})
