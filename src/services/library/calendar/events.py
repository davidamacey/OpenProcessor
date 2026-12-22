"""``GET {L}/calendar/events``: the calendar entries that start in a window.

The window is ``from`` to ``to``, both ISO dates and inclusive, at most :data:`MAX_WINDOW_DAYS` days
(UTC midnights; a timed entry is shown at its own local time). Only calendars switched on are read. The
entries come from stored rows by one statement over ``ix_calendar_events_start`` and
``ix_calendar_events_date``. A recurring entry's occurrences are stored rows too (listed by Google when the
calendar is synced, :mod:`src.services.library.calendar.google_sync`), and each carries the
``calendar_event_id`` of its own row: nothing is expanded here, so a read costs the same whatever rule an
invitation holds.

The page is the next ``limit`` entries in (start, entry key) order, by a keyset cursor over that pair. A
private or confidential entry shows the served word instead of its title; its place and description are
never served.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from src.db.repos import library_calendar as repo, library_people_reads
from src.db.session import project_tx
from src.domain.calendar_events import zone_of
from src.domain.calendar_words import PRIVATE_SUMMARY, PRIVATE_VISIBILITIES
from src.schemas.curation.library_calendar import (
    CalendarEntryRow,
    CalendarEventRow,
    CalendarEvents,
    CalendarEventsQuery,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

SORT_ID = 'calendar_events'
MAX_WINDOW_DAYS = 800
UTC = dt.UTC


def _invalid(message: str) -> Exception:
    return rejection(400, 'invalid_request', message)


def window_of(q: CalendarEventsQuery) -> tuple[dt.datetime, dt.datetime, dt.date, dt.date]:
    """``(lo, hi, first, last)``: the UTC instants ``[lo, hi)`` and the inclusive dates of the window."""
    try:
        first, last = dt.date.fromisoformat(q.from_), dt.date.fromisoformat(q.to)
    except ValueError:
        raise _invalid('from and to are ISO dates (YYYY-MM-DD)') from None
    if last < first:
        raise _invalid('to is before from')
    if (last - first).days >= MAX_WINDOW_DAYS:
        raise _invalid(f'the window is at most {MAX_WINDOW_DAYS} days')
    lo = dt.datetime.combine(first, dt.time.min, tzinfo=UTC)
    return (
        lo,
        dt.datetime.combine(last + dt.timedelta(days=1), dt.time.min, tzinfo=UTC),
        first,
        last,
    )


def _after(cursor: str | None) -> tuple[dt.datetime, int] | None:
    if cursor is None:
        return None
    start, key = decode_cursor(cursor, sort_id=SORT_ID)
    try:
        return dt.datetime.fromisoformat(str(start)), int(key)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


def _local(moment: dt.datetime | None, zone: str) -> str | None:
    if moment is None:
        return None
    return moment.astimezone(zone_of(zone)).replace(tzinfo=None).isoformat(timespec='seconds')


def entry_row(entry: repo.EntryRow) -> CalendarEventRow:
    private = entry.visibility in PRIVATE_VISIBILITIES
    return CalendarEventRow(
        calendar_event_id=str(entry.calendar_event_id),
        summary=PRIVATE_SUMMARY if private else entry.summary,
        start=entry.start_date.isoformat()
        if entry.start_date is not None
        else _local(entry.start_at, entry.time_zone) or '',
        end=entry.end_date.isoformat()
        if entry.end_date is not None
        else _local(entry.end_at, entry.time_zone),
        all_day=entry.start_date is not None,
        event_type=entry.event_type,
        source_title=entry.source_title,
    )


def _linked_row(
    entry: repo.EntryRow, persons: dict[int, library_people_reads.PersonRow]
) -> CalendarEntryRow:
    person = persons.get(entry.person_entity_key) if entry.person_entity_key is not None else None
    return CalendarEntryRow(
        **entry_row(entry).model_dump(),
        person_id=None if person is None else str(person.person_id),
        person_name=None if person is None else person.name,
    )


async def list_events(
    session: AsyncSession, project: uuid.UUID, q: CalendarEventsQuery
) -> CalendarEvents:
    """One page of the entries that start in the window.

    Raises:
        RequestRejectedError: ``400 invalid_request`` for a bad or too wide window.
        CursorError: a cursor this route did not serve (400 at the router).
    """
    lo, hi, first, last = window_of(q)
    after = _after(q.cursor)
    async with project_tx(session, project):
        found = await repo.window_page(
            session, project, lo, hi, first, last, after, q.limit + 1, q.event_type
        )
        total = await repo.window_total(session, project, lo, hi, first, last, q.event_type)
        page = found[: q.limit]
        persons = await library_people_reads.persons_of_keys(
            session,
            project,
            [e.person_entity_key for e in page if e.person_entity_key is not None],
        )
    return CalendarEvents(
        events=[_linked_row(e, persons) for e in page],
        next_cursor=(
            encode_cursor(
                SORT_ID,
                [page[-1].sort_at.isoformat(timespec='microseconds'), page[-1].calendar_event_key],
            )
            if len(found) > q.limit
            else None
        ),
        total=min(total, repo.TOTAL_CAP),
        total_capped=total > repo.TOTAL_CAP,
    )
