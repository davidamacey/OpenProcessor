"""The statements of the albums of calendar entries.

Every function takes a session inside ``project_tx`` and never commits; every read is by set, never one query per
album or entry. The entries a rule names are read by ``uq_calendar_events_event_id``
``(project_id, calendar_event_id)``; an album by ``uq_smart_albums_calendar_event`` (K1), the suggestions and
their cap by ``ix_smart_albums_state`` (K2) and an album's overrides by the primary key of
``smart_album_overrides`` (K3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.library_advanced import CalendarEvent


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class EntryTimes:
    """The fields of an entry that make its window (:class:`~src.domain.calendar_albums.EntryTimes`)."""

    calendar_event_id: uuid.UUID
    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    time_zone: str


async def entry_times(
    session: AsyncSession, project: uuid.UUID, entry_ids: Sequence[uuid.UUID]
) -> list[EntryTimes]:
    """The entries among ``entry_ids`` (public ids), in one statement; an id no entry holds is left out."""
    if not entry_ids:
        return []
    rows = await session.execute(
        select(
            CalendarEvent.calendar_event_id,
            CalendarEvent.start_at,
            CalendarEvent.end_at,
            CalendarEvent.start_date,
            CalendarEvent.end_date,
            CalendarEvent.time_zone,
        ).where(
            CalendarEvent.project_id == project,
            CalendarEvent.calendar_event_id.in_(list(entry_ids)),
        )
    )
    return [EntryTimes(*r) for r in rows]
