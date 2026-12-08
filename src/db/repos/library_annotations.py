"""The marks of photos as ``photo_state`` holds them now: what a library act compares with."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.gallery import PhotoState
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterable

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class PhotoMarks:
    """One photo's marks; a photo with no ``photo_state`` row yet has none of them."""

    favourite: bool = False
    pick: str = 'none'
    hidden: bool = False
    archived: bool = False
    trashed_at: dt.datetime | None = None
    locked: bool = False


def marks_statement(
    project: uuid.UUID, photo_keys: list[int]
) -> Select[int, bool, str, bool, bool, dt.datetime | None, bool]:
    """The marks of the photos by ``photo_state``'s primary key."""
    return select(
        PhotoState.photo_key,
        PhotoState.favourite,
        PhotoState.pick,
        PhotoState.hidden,
        PhotoState.archived,
        PhotoState.trashed_at,
        PhotoState.locked,
    ).where(PhotoState.project_id == project, any_of(PhotoState.photo_key, photo_keys))


async def photo_marks(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, PhotoMarks]:
    """The marks of each photo that has a row, in one statement."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    rows = await session.execute(marks_statement(project, wanted))
    return {
        r.photo_key: PhotoMarks(r.favourite, r.pick, r.hidden, r.archived, r.trashed_at, r.locked)
        for r in rows
    }
