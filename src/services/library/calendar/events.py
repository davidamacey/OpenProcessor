"""``GET {L}/calendar/events``: the calendar entries that start in a window, recurring ones expanded.

The window is ``from`` to ``to``, both ISO dates and inclusive, at most :data:`MAX_WINDOW_DAYS` days
(UTC midnights; a timed entry is shown at its own local time). Only calendars switched on are read. Stored
entries come from one statement over ``ix_calendar_events_start`` and ``ix_calendar_events_date``; a
recurring entry is stored once with its rule lines, so its occurrences in the window are made here
(:mod:`src.domain.calendar_recurrence`), leaving out the occurrences Google changed or cancelled (each
stored as an entry of its own). An occurrence carries the ``calendar_event_id`` of its recurring entry.

The page is the next ``limit`` of the two sources together, in (start, entry key) order, by a keyset cursor
over that pair. A private or confidential entry shows the served word instead of its title; its place and
description are never served.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_calendar as repo
from src.db.session import project_tx
from src.domain.calendar_recurrence import Master, occurrences, original_key, zone_of
from src.domain.calendar_words import PRIVATE_SUMMARY, PRIVATE_VISIBILITIES
from src.schemas.curation.library_create import (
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


@dataclass(frozen=True)
class Shown:
    """One row of the list: a stored entry, or one occurrence of a recurring one."""

    sort_at: dt.datetime
    key: int
    entry: repo.EntryRow
    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None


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


def _stored(row: repo.EntryRow) -> Shown:
    return Shown(
        row.sort_at,
        row.calendar_event_key,
        row,
        row.start_at,
        row.end_at,
        row.start_date,
        row.end_date,
    )


def _occurrences_of(
    master: repo.MasterRow,
    instances: list[repo.InstanceRow],
    lo: dt.datetime,
    hi: dt.datetime,
) -> list[Shown]:
    entry = master.entry
    skip = {
        i.original_start
        for i in instances
        if i.source_key == master.source_key and i.recurring_event_id == master.external_id
    }
    rule = Master(
        entry.start_at,
        entry.end_at,
        entry.start_date,
        entry.end_date,
        entry.time_zone,
        master.recurrence,
    )
    return [
        Shown(
            o.start_at or original_key(o.start_date or dt.date.min),
            entry.calendar_event_key,
            entry,
            o.start_at,
            o.end_at,
            o.start_date,
            o.end_date,
        )
        for o in occurrences(rule, lo, hi, skip=skip)
    ]


def _all_occurrences(
    masters: list[repo.MasterRow],
    instances: list[repo.InstanceRow],
    lo: dt.datetime,
    hi: dt.datetime,
) -> list[Shown]:
    """The occurrences of every recurring entry in the window (rule arithmetic: off the event loop)."""
    return [s for m in masters for s in _occurrences_of(m, instances, lo, hi)]


def _local(moment: dt.datetime | None, zone: str) -> str | None:
    if moment is None:
        return None
    return moment.astimezone(zone_of(zone)).replace(tzinfo=None).isoformat(timespec='seconds')


def _row(shown: Shown) -> CalendarEventRow:
    entry = shown.entry
    all_day = shown.start_date is not None
    private = entry.visibility in PRIVATE_VISIBILITIES
    return CalendarEventRow(
        calendar_event_id=str(entry.calendar_event_id),
        summary=PRIVATE_SUMMARY if private else entry.summary,
        start=shown.start_date.isoformat()
        if shown.start_date is not None
        else _local(shown.start_at, entry.time_zone) or '',
        end=shown.end_date.isoformat()
        if shown.end_date is not None
        else _local(shown.end_at, entry.time_zone),
        all_day=all_day,
        event_type=entry.event_type,
        source_title=entry.source_title,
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
        stored = await repo.window_page(session, project, lo, hi, first, last, after, q.limit + 1)
        total = await repo.window_total(session, project, lo, hi, first, last)
        masters = await repo.recurring_masters(session, project, hi, last)
        instances = await repo.instances_of(
            session, [m.source_key for m in masters], [m.external_id for m in masters]
        )
    made = await asyncio.to_thread(_all_occurrences, masters, instances, lo, hi)
    total += len(made)
    ahead = [s for s in made if after is None or (s.sort_at, s.key) > after]
    merged = sorted([*map(_stored, stored), *ahead], key=lambda s: (s.sort_at, s.key))
    page = merged[: q.limit]
    more = len(merged) > q.limit
    return CalendarEvents(
        events=[_row(s) for s in page],
        next_cursor=(
            encode_cursor(
                SORT_ID, [page[-1].sort_at.isoformat(timespec='microseconds'), page[-1].key]
            )
            if more
            else None
        ),
        total=min(total, repo.TOTAL_CAP),
        total_capped=total > repo.TOTAL_CAP,
    )
