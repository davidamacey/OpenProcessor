"""The trash: moving photos in and out, and the list of what is in it.

Moving is a photo act (:mod:`src.services.library.annotations`): a ``trashed`` or ``untrashed``
claim per photo, and the visibility follows from the fold. The list is :func:`query.build` over the
order ``trashed`` (``ix_photo_state_trashed``), with the days each photo has left.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from src.config.retention import TRASH_RETENTION_DAYS
from src.db.repos.library_trash import trashed_at_of
from src.db.session import project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_organise import TrashPage, TrashTile
from src.services.library import query
from src.services.library.tiles import tiles_for


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def days_left(trashed_at: dt.datetime, now: dt.datetime) -> int:
    """Whole days the photo stays: the retention less the whole days since it was trashed."""
    return max(0, TRASH_RETENTION_DAYS - (now - trashed_at).days)


async def list_trash(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> TrashPage:
    """One page of the trash, newest trashed first.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    async with project_tx(session, project):
        scope = await query.library_scope(session, project)
        spec = query.ListSpec(LibraryFilterSpec(visibility='trash'), order='trashed')
        page = await query.page_keys(session, scope, spec, cursor=cursor, limit=limit)
        total = await query.count(session, scope, spec)
        when = await trashed_at_of(session, project, page.photo_keys)
        keys = [k for k in page.photo_keys if k in when]
        tiles = await tiles_for(session, scope, keys)
    now = dt.datetime.now(dt.UTC)
    return TrashPage(
        photos=[
            TrashTile(
                **tile.model_dump(),
                trashed_at=when[k].isoformat(),
                days_left=days_left(when[k], now),
            )
            for k, tile in zip(keys, tiles, strict=True)
        ],
        retention_days=TRASH_RETENTION_DAYS,
        next_cursor=page.next_cursor,
        **total.as_wire(),
    )
