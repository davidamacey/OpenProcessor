"""The statements of the birthday link: one entry (and the rest of its series) set to a person, or cleared.

Every function takes a session inside ``project_tx`` and never commits. An entry is read by its wire id through
``uq_calendar_events_event_id``; the occurrences of its series are updated by ``ix_calendar_events_instances``
(``source_key, recurring_event_id``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import or_, select, update

from src.db.models.library_advanced import CalendarEvent


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class LinkTarget:
    calendar_event_key: int
    source_key: int
    recurring_event_id: str | None
    event_type: str


async def target_of(
    session: AsyncSession, project: uuid.UUID, calendar_event_id: uuid.UUID
) -> LinkTarget | None:
    """The entry with this wire id, by ``uq_calendar_events_event_id``."""
    found = (
        await session.execute(
            select(
                CalendarEvent.calendar_event_key,
                CalendarEvent.source_key,
                CalendarEvent.recurring_event_id,
                CalendarEvent.event_type,
            ).where(
                CalendarEvent.project_id == project,
                CalendarEvent.calendar_event_id == calendar_event_id,
            )
        )
    ).first()
    return None if found is None else LinkTarget(*found)


async def set_person(
    session: AsyncSession, project: uuid.UUID, target: LinkTarget, person_key: int | None
) -> int:
    """Link the entry and every other occurrence of its series to a person (``None`` clears the link);
    the entries changed."""
    same = CalendarEvent.calendar_event_key == target.calendar_event_key
    if target.recurring_event_id is not None:
        same = or_(
            same,
            (CalendarEvent.source_key == target.source_key)
            & (CalendarEvent.recurring_event_id == target.recurring_event_id),
            (CalendarEvent.source_key == target.source_key)
            & (CalendarEvent.external_id == target.recurring_event_id),
        )
    result = await session.execute(
        update(CalendarEvent)
        .where(CalendarEvent.project_id == project, same)
        .values(person_entity_key=person_key)
        .execution_options(preserve_rowcount=True)
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
