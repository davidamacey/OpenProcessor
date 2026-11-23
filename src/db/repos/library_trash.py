"""Reads of the trash: when each trashed photo was trashed."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.gallery import PhotoState
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession


async def trashed_at_of(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, dt.datetime]:
    """``trashed_at`` of each of the photos that is in the trash, one statement (``photo_state``'s
    primary key)."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(PhotoState.photo_key, PhotoState.trashed_at).where(
            PhotoState.project_id == project,
            any_of(PhotoState.photo_key, wanted),
            PhotoState.trashed_at.is_not(None),
        )
    )
    return {r.photo_key: r.trashed_at for r in rows}
