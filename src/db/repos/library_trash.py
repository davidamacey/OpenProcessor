"""Reads of the trash: when each photo was trashed, what emptying it would erase, what has expired."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from sqlalchemy import select, text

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


async def hidden_of(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> set[int]:
    """The photos of ``photo_keys`` that are hidden, one statement (``photo_state``'s primary key)."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return set()
    rows = await session.execute(
        select(PhotoState.photo_key).where(
            PhotoState.project_id == project,
            any_of(PhotoState.photo_key, wanted),
            PhotoState.hidden,
        )
    )
    return {r.photo_key for r in rows}


@dataclass(frozen=True)
class TrashCounts:
    """What emptying the trash up to a watermark erases: photos, the objects found on them (``items``
    rows) and their faces."""

    n_photos: int
    n_items: int
    n_faces: int


# One statement: the trashed photos up to the watermark (ix_photo_state_trashed) joined to their items
# (ix_items_photo_key) and faces (ix_faces_photo_key); the CTE is read three times, so it is
# materialised once.
_COUNTS = text(
    """WITH t AS MATERIALIZED (
  SELECT photo_key FROM photo_state
  WHERE project_id = :p AND trashed_at IS NOT NULL AND trashed_at <= :watermark
)
SELECT (SELECT count(*) FROM t) AS n_photos,
       (SELECT count(*) FROM items i JOIN t ON i.photo_key = t.photo_key
         WHERE i.project_id = :p) AS n_items,
       (SELECT count(*) FROM faces f JOIN t ON f.photo_key = t.photo_key
         WHERE f.project_id = :p) AS n_faces"""
)
_EXPIRED = text(
    """SELECT EXISTS (
  SELECT 1 FROM photo_state
  WHERE project_id = :p AND trashed_at IS NOT NULL AND trashed_at < :cutoff
  LIMIT 1) AS any_expired"""
)
_NOW = text('SELECT now() AS now')
_CUTOFF = text('SELECT now() - make_interval(days => :days) AS cutoff')


async def trash_counts(
    session: AsyncSession, project: uuid.UUID, watermark: dt.datetime
) -> TrashCounts:
    """The three counts of the trash up to ``watermark``, set-based."""
    row = (await session.execute(_COUNTS, {'p': project, 'watermark': watermark})).one()
    return TrashCounts(int(row.n_photos), int(row.n_items), int(row.n_faces))


async def database_now(session: AsyncSession) -> dt.datetime:
    """The database's clock: the watermark of an empty and the base of the expiry cutoff, so both
    compare ``trashed_at`` (written by the database) with one clock."""
    return cast('dt.datetime', (await session.execute(_NOW)).scalar_one())


async def expiry_cutoff(session: AsyncSession, retention_days: int) -> dt.datetime:
    """The moment before which a trashed photo has outlived ``retention_days``."""
    return cast(
        'dt.datetime', (await session.execute(_CUTOFF, {'days': retention_days})).scalar_one()
    )


async def has_expired(session: AsyncSession, project: uuid.UUID, cutoff: dt.datetime) -> bool:
    """Whether any photo of the project was trashed before ``cutoff`` (the trash index, one row)."""
    return bool((await session.execute(_EXPIRED, {'p': project, 'cutoff': cutoff})).scalar_one())
