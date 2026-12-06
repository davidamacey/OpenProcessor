"""The statements of the phone connect codes (chapter 16, lane L-DC): the library a person owns, a new code,
and the single use of a code.

Every function takes a session already inside a transaction and never commits; each statement is a module
constant so the plan test reads the very text the code sends. A code is kept as its SHA-256 and found by
that, the primary key of ``phone_connect_codes``.

* ``OWNED_SQL``: the library a person owns, by its unique slug and the owner index of ``project_members`` (``uq_project_members_owner``).
* ``INSERT_SQL``: one new code.
* ``LOCK_SQL``: the live code of a hash, row-locked, so two calls that present the same code cannot both
  win: the second waits, then finds ``used_at`` set and no live row (PostgreSQL 18, "The Locking Clause",
  https://www.postgresql.org/docs/18/sql-select.html#SQL-FOR-UPDATE-SHARE).
* ``USE_SQL``: spend the code in the transaction that locked it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

OWNED_SQL: Final = text(
    'SELECT p.id FROM projects p JOIN project_members m ON m.project_id = p.id '
    "WHERE p.slug = :slug AND m.user_key = :user AND m.role = 'owner' AND p.status <> 'deleting'"
)
INSERT_SQL: Final = text(
    'INSERT INTO phone_connect_codes '
    '(code_sha256, user_key, project_id, device_name, platform, challenge, state, expires_at) '
    'VALUES (:digest, :user, :project, :device_name, :platform, :challenge, :state, :expires_at)'
)
LOCK_SQL: Final = text(
    'SELECT user_key, device_name, challenge FROM phone_connect_codes '
    'WHERE code_sha256 = :digest AND pairing_id IS NULL AND used_at IS NULL AND expires_at > :now FOR UPDATE'
)
USE_SQL: Final = text('UPDATE phone_connect_codes SET used_at = :now WHERE code_sha256 = :digest')


@dataclass(frozen=True, slots=True)
class LiveCode:
    """A code that is unused and unexpired: whose it is, the device's name and the challenge it holds."""

    user_key: int
    device_name: str
    challenge: str


async def owned_library(session: AsyncSession, user_key: int, slug: str) -> uuid.UUID | None:
    """The id of the library ``slug`` when the person owns it, else ``None``."""
    found = await session.execute(OWNED_SQL, {'slug': slug, 'user': user_key})
    return found.scalar_one_or_none()


async def insert_code(
    session: AsyncSession,
    *,
    digest: bytes,
    user_key: int,
    project: uuid.UUID,
    device_name: str,
    platform: str,
    challenge: str,
    state: str,
    expires_at: dt.datetime,
) -> None:
    await session.execute(
        INSERT_SQL,
        {
            'digest': digest,
            'user': user_key,
            'project': project,
            'device_name': device_name,
            'platform': platform,
            'challenge': challenge,
            'state': state,
            'expires_at': expires_at,
        },
    )


async def lock_live_code(session: AsyncSession, digest: bytes, now: dt.datetime) -> LiveCode | None:
    """The code of ``digest`` if it is live at ``now``, its row locked until the transaction ends."""
    row = (await session.execute(LOCK_SQL, {'digest': digest, 'now': now})).one_or_none()
    return None if row is None else LiveCode(int(row.user_key), row.device_name, row.challenge)


async def use_code(session: AsyncSession, digest: bytes, now: dt.datetime) -> None:
    await session.execute(USE_SQL, {'digest': digest, 'now': now})
