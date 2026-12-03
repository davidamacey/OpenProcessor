"""The email outbox: the writer's statement (chapter 15 INTERFACE section 4).

Every function takes a session and never commits. The writer runs in the transaction of the event that causes the
mail, in any bound scope: row security lets any scope insert a row for another person and lets only that person,
or the system, read it back. So the insert reads nothing (no ``RETURNING``, no ``ON CONFLICT``) and a person's
preferences are out of its sight: the tick applies them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from src.db.models.sharing import NotificationOutbox


if TYPE_CHECKING:
    import datetime as dt

    from sqlalchemy.ext.asyncio import AsyncSession

DEDUPE_CONSTRAINT = 'uq_notification_outbox_dedupe'


async def insert_outbox(
    session: AsyncSession,
    *,
    user_key: int,
    kind: str,
    payload: dict[str, Any],
    dedupe_key: str,
    send_after: dt.datetime | None,
) -> None:
    """Write one row for ``user_key`` in the caller's transaction. A second row with the same ``dedupe_key`` is
    dropped (at-least-once writers may repeat an event). ``send_after`` ``None`` is now."""
    values: dict[str, Any] = {
        'user_key': user_key,
        'kind': kind,
        'payload': payload,
        'dedupe_key': dedupe_key,
    }
    if send_after is not None:
        values['send_after'] = send_after
    # A plain insert in a savepoint: ``ON CONFLICT`` makes PostgreSQL read the other rows under the writer's
    # scope, which row security refuses (nobody reads a row for another person), and ``RETURNING`` likewise.
    # The unique key refuses a repeated event; the savepoint keeps the caller's transaction alive.
    try:
        async with session.begin_nested():
            await session.execute(pg_insert(NotificationOutbox).values(**values).inline())
    except IntegrityError as exc:
        if DEDUPE_CONSTRAINT not in str(exc.orig):
            raise
