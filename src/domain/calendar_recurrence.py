"""The occurrences of a recurring calendar entry inside a window.

Google lists a recurring entry once, as its first occurrence plus the lines of its ``recurrence`` (RRULE,
RDATE, EXRULE and EXDATE, RFC 5545). The entries are synced with ``singleEvents=false`` (see
:mod:`src.services.library.calendar.google_api`), so the occurrences are made here, inside the window a
caller asks for, with ``python-dateutil`` (``rrulestr`` with ``forceset=True``,
https://dateutil.readthedocs.io/en/stable/rrule.html#rrulestr-examples). A timed entry expands in the
wall clock of its own time zone (a 09:00 meeting stays at 09:00 across a clock change), an all-day entry
over dates. An occurrence that Google changed or cancelled is its own stored entry (an "exception", with
``recurring_event_id`` and ``original_start``); the caller passes those starts in ``skip`` and the
occurrence they replace is left out.

Pure: no database, no network. An entry whose rule dateutil cannot read (an ``UNTIL`` in the wrong form
for its start, an unknown time zone in an ``EXDATE``) has no occurrences rather than failing the page.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dateutil.rrule import rruleset, rrulestr


if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence

UTC = dt.UTC
MAX_OCCURRENCES = 2_000
"""The most occurrences one entry gives one window (a daily entry over a year is 366)."""


@dataclass(frozen=True)
class Master:
    """A recurring entry as stored: its first occurrence and its rule lines."""

    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    time_zone: str
    recurrence: Sequence[str]


@dataclass(frozen=True)
class Occurrence:
    """One occurrence: a timed one has ``start_at`` (UTC), an all-day one ``start_date``.
    ``original_start`` is the key an exception of this occurrence is stored under: the instant, or
    midnight UTC of the date."""

    start_at: dt.datetime | None
    end_at: dt.datetime | None
    start_date: dt.date | None
    end_date: dt.date | None
    original_start: dt.datetime


def zone_of(name: str) -> ZoneInfo:
    """The zone ``name``, or UTC when it is not one the system knows."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return ZoneInfo('UTC')


def original_key(day: dt.date) -> dt.datetime:
    """The ``original_start`` an all-day occurrence of ``day`` is stored under."""
    return dt.datetime.combine(day, dt.time.min, tzinfo=UTC)


def occurrences(
    master: Master,
    window_start: dt.datetime,
    window_end: dt.datetime,
    *,
    skip: Collection[dt.datetime] = (),
    limit: int = MAX_OCCURRENCES,
) -> list[Occurrence]:
    """The occurrences that start in ``[window_start, window_end)`` (aware UTC instants; an all-day
    occurrence counts by its date at midnight UTC), in order, at most ``limit``.

    The first occurrence (the entry itself) is included when it falls in the window. ``skip`` holds the
    ``original_start`` of every occurrence an exception replaced or cancelled.
    """
    if not master.recurrence:
        return []
    try:
        found = list(_expand(master, window_start, window_end, limit + len(skip)))
    except (ValueError, OverflowError, TypeError):
        return []
    kept = [o for o in found if o.original_start not in skip]
    return kept[:limit]


def _expand(
    master: Master, window_start: dt.datetime, window_end: dt.datetime, cap: int
) -> Iterator[Occurrence]:
    if master.start_date is not None and master.end_date is not None:
        yield from _all_day(
            master, master.start_date, master.end_date, window_start, window_end, cap
        )
    elif master.start_at is not None:
        yield from _timed(master, master.start_at, master.end_at, window_start, window_end, cap)


def _rules(master: Master, start: dt.datetime) -> rruleset:
    rules = rrulestr('\n'.join(master.recurrence), dtstart=start, forceset=True, tzids=zone_of)
    assert isinstance(rules, rruleset)
    return rules


def _all_day(
    master: Master,
    first_day: dt.date,
    last_day: dt.date,
    window_start: dt.datetime,
    window_end: dt.datetime,
    cap: int,
) -> Iterator[Occurrence]:
    first = dt.datetime.combine(first_day, dt.time.min)
    span = last_day - first_day
    ends = window_end.replace(tzinfo=None)
    for moment in _rules(master, first).xafter(
        window_start.replace(tzinfo=None), count=cap, inc=True
    ):
        if moment >= ends:
            return
        day = moment.date()
        yield Occurrence(None, None, day, day + span, original_key(day))


def _timed(
    master: Master,
    first_start: dt.datetime,
    first_end: dt.datetime | None,
    window_start: dt.datetime,
    window_end: dt.datetime,
    cap: int,
) -> Iterator[Occurrence]:
    zone = zone_of(master.time_zone)
    length = None if first_end is None else first_end - first_start
    rules = _rules(master, first_start.astimezone(zone))
    for moment in rules.xafter(window_start.astimezone(zone), count=cap, inc=True):
        started = moment.astimezone(UTC)
        if started >= window_end:
            return
        yield Occurrence(started, None if length is None else started + length, None, None, started)
