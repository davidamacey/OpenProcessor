"""The statements of deleting a person (chapter 13): schedule, cancel, who is due, and the tombstone.

Every function takes a session already inside a transaction and never commits, like the other sign-in
statements (``accounts``).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import select, update

from src.db.models.accounts import User
from src.db.repos.deployment_counters import bump_accounts_revision
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession


async def schedule_deletion(
    session: AsyncSession, user_key: int, now: dt.datetime, delete_after: dt.datetime
) -> None:
    """One ``UPDATE``: state ``deleting`` and the day it is carried out."""
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(state='deleting', delete_after=delete_after, updated_at=now)
    )
    await bump_accounts_revision(session)


async def cancel_deletion(
    session: AsyncSession, user_key: int, state: str, now: dt.datetime
) -> None:
    """One ``UPDATE`` back to ``state`` with no delete day."""
    await session.execute(
        update(User)
        .where(User.user_key == user_key)
        .values(state=state, delete_after=None, updated_at=now)
    )
    await bump_accounts_revision(session)


async def people_due_for_deletion(
    session: AsyncSession, now: dt.datetime, limit: int
) -> list[tuple[int, uuid.UUID]]:
    """``(user_key, id)`` of people whose grace has ended, longest overdue first (A15, ``ix_users_delete_after``)."""
    result = await session.execute(
        select(User.user_key, User.id)
        .where(User.state == 'deleting', User.delete_after <= now)
        .order_by(User.delete_after)
        .limit(limit)
    )
    return [(int(key), public_id) for key, public_id in result.all()]


async def tombstone_user(session: AsyncSession, user_key: int, now: dt.datetime) -> bool:
    """The one ``UPDATE`` that makes a person a tombstone: state ``deleted`` and email, name, hashes and
    provider subject cleared together (the table's check holds them to it). The row stays so every claim,
    job and audit row that names the person stays valid. Whether a row changed."""
    result = await session.execute(
        update(User)
        .where(User.user_key == user_key, User.state == 'deleting')
        .values(
            state='deleted',
            deleted_at=now,
            updated_at=now,
            email=None,
            display_name='',
            password_hash=None,
            pin_hash=None,
            oidc_issuer=None,
            oidc_subject=None,
            require_passkey=False,
        )
    )
    changed = rows_affected(result) == 1
    if changed:
        await bump_accounts_revision(session)
    return changed
