"""An ICS calendar (a file or a link's answer) as the rows ``calendar_events`` stores.

Parsing is ``icalendar`` (https://icalendar.readthedocs.io/en/latest/) and the occurrences of repeating entries
are ``recurring-ical-events`` (https://recurring-ical-events.readthedocs.io/en/latest/reference/api.html,
``of(calendar, skip_bad_series=True).between(start, stop)``): neither is written again here. Only the fields
the library keeps are read, as for a Google entry (``src/domain/calendar_events.py``): summary, place, start,
end, class (visibility), status and, only when the library keeps descriptions, the description. Never
attendees, organiser, attachments or links.

A repeating entry is stored as its occurrences inside the window (the library's oldest photo to a year ahead),
each an entry of its own with the series id as ``recurring_event_id``, as Google's are. A yearly repeating
all-day entry is typed ``birthday``: a person confirms whose it is (``birthdays.py``). Bounds, because a link
is a stranger's text: :data:`MAX_ENTRIES` entries in one file, a rule finer than daily, and an entry with no start, is skipped (the first would
expand to minutes of work for no photo), at most :data:`MAX_PER_SERIES` occurrences of one series and
:data:`MAX_ROWS` rows in all; what was cut is counted, never silent.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

import recurring_ical_events
from icalendar import Calendar
from icalendar.error import IncompleteComponent, InvalidCalendar

from src.domain.calendar_events import UTC, original_key, zone_of


if TYPE_CHECKING:
    from icalendar import Event

MAX_ENTRIES: Final = 20_000
MAX_PER_SERIES: Final = 2_000
MAX_ROWS: Final = 20_000
FINE_FREQUENCIES: Final = frozenset({'SECONDLY', 'MINUTELY', 'HOURLY'})
VISIBILITY: Final = {'PUBLIC': 'public', 'PRIVATE': 'private', 'CONFIDENTIAL': 'confidential'}
STATUS: Final = {'TENTATIVE': 'tentative', 'CONFIRMED': 'confirmed'}
BIRTHDAY: Final = 'birthday'


class IcsError(ValueError):
    """The text is not a calendar this server will read; ``code`` is the word the answer names."""

    def __init__(self, code: Literal['ics_invalid', 'ics_too_large'], message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Feed:
    """What an ICS text holds: its title and zone, the rows to store and what was left out."""

    title: str | None
    time_zone: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    capped: int = 0
    skipped: int = 0


def _text(component: Any, name: str) -> str | None:
    value = component.get(name)
    return str(value).strip() or None if value is not None else None


def _is_fine(component: Any) -> bool:
    rule = component.get('RRULE')
    return rule is not None and any(
        str(f).upper() in FINE_FREQUENCIES for f in rule.get('FREQ', ())
    )


def _is_yearly(component: Any) -> bool:
    rule = component.get('RRULE')
    return rule is not None and [str(f).upper() for f in rule.get('FREQ', ())] == ['YEARLY']


def _is_series(component: Any) -> bool:
    return any(component.get(n) is not None for n in ('RRULE', 'RDATE', 'RECURRENCE-ID'))


def _moment(
    value: dt.date | dt.datetime, zone: str
) -> tuple[dt.datetime | None, dt.date | None, str]:
    """``(instant, date, zone)`` of a start or end: a timed one is an instant (a floating one is read in the
    calendar's zone), an all-day one a date."""
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=zone_of(zone)).astimezone(UTC), None, zone
        name = getattr(value.tzinfo, 'key', None)
        return value.astimezone(UTC), None, name if isinstance(name, str) else zone
    return None, value, zone


def _row(
    entry: Event,
    *,
    zone: str,
    keep_description: bool,
    now: dt.datetime,
    yearly: set[str],
    series: set[str],
) -> dict[str, Any] | None:
    uid = _text(entry, 'UID')
    status = STATUS.get((_text(entry, 'STATUS') or '').upper(), 'confirmed')
    if uid is None or (_text(entry, 'STATUS') or '').upper() == 'CANCELLED':
        return None
    try:
        first, last = entry.start, entry.end
    except (IncompleteComponent, InvalidCalendar):
        return None
    start_at, start_date, entry_zone = _moment(first, zone)
    end_at, end_date, _ = _moment(last, zone)
    in_series = uid in series
    original = None
    if in_series:
        original = start_at if start_at is not None else original_key(start_date)  # type: ignore[arg-type]
    when = start_at.isoformat() if start_at is not None else str(start_date)
    stamp = entry.get('LAST-MODIFIED') or entry.get('DTSTAMP')
    updated = stamp.dt if stamp is not None and isinstance(stamp.dt, dt.datetime) else now
    return {
        'external_id': f'{uid}@{when}' if in_series else uid,
        'recurring_event_id': uid if in_series else None,
        'original_start': original,
        'recurrence': None,
        'summary': _text(entry, 'SUMMARY') or '',
        'description': _text(entry, 'DESCRIPTION') if keep_description else None,
        'location_text': _text(entry, 'LOCATION'),
        'start_at': start_at,
        'end_at': end_at,
        'start_date': start_date,
        'end_date': end_date,
        'time_zone': entry_zone,
        'event_type': BIRTHDAY if start_date is not None and uid in yearly else 'default',
        'status': status,
        'visibility': VISIBILITY.get((_text(entry, 'CLASS') or '').upper(), 'default'),
        'updated_at': updated if updated.tzinfo is not None else updated.replace(tzinfo=UTC),
    }


def _read(data: bytes) -> Calendar:
    try:
        calendar = Calendar.from_ical(data)
    except (ValueError, KeyError, IndexError) as exc:
        raise IcsError('ics_invalid', 'this is not a calendar file (ICS)') from exc
    if not isinstance(calendar, Calendar):
        raise IcsError('ics_invalid', 'this is not a calendar file (ICS)')
    return calendar


def parse(
    data: bytes,
    *,
    window: tuple[dt.date, dt.date],
    keep_description: bool,
    now: dt.datetime,
    fallback_zone: str = 'UTC',
) -> Feed:
    """The rows of an ICS text for the entries that start in ``window`` (two dates, inclusive).

    Raises:
        IcsError: ``ics_invalid`` when the text is not a calendar; ``ics_too_large`` when it holds more than
            :data:`MAX_ENTRIES` entries.
    """
    return parse_calendar(
        _read(data),
        window=window,
        keep_description=keep_description,
        now=now,
        fallback_zone=fallback_zone,
    )


def parse_calendar(
    calendar: Calendar,
    *,
    window: tuple[dt.date, dt.date],
    keep_description: bool,
    now: dt.datetime,
    fallback_zone: str = 'UTC',
) -> Feed:
    """:func:`parse` for a calendar already read (a CalDAV pass merges many into one). The calendar is
    changed: its entries the library does not keep are dropped.

    Raises:
        IcsError: as :func:`parse`.
    """
    entries = [c for c in calendar.subcomponents if c.name == 'VEVENT']
    if len(entries) > MAX_ENTRIES:
        raise IcsError('ics_too_large', f'this calendar holds more than {MAX_ENTRIES} entries')
    kept = [c for c in entries if c.get('DTSTART') is not None and not _is_fine(c)]
    zone = _text(calendar, 'X-WR-TIMEZONE') or fallback_zone
    feed = Feed(_text(calendar, 'X-WR-CALNAME'), zone, skipped=len(entries) - len(kept))
    calendar.subcomponents[:] = [c for c in calendar.subcomponents if c.name != 'VEVENT'] + kept
    series = {u for c in kept if _is_series(c) and (u := _text(c, 'UID')) is not None}
    yearly = {u for c in kept if _is_yearly(c) and (u := _text(c, 'UID')) is not None}
    try:
        found = recurring_ical_events.of(calendar, skip_bad_series=True).between(*window)
    except (ValueError, KeyError, TypeError) as exc:
        raise IcsError('ics_invalid', 'this calendar has an entry that cannot be read') from exc
    taken: Counter[str] = Counter()
    now_utc = now.astimezone(UTC)
    for entry in sorted(found, key=_order):
        row = _row(
            entry,
            zone=zone,
            keep_description=keep_description,
            now=now_utc,
            yearly=yearly,
            series=series,
        )
        if row is None:
            continue
        key = row['recurring_event_id'] or row['external_id']
        taken[key] += 1
        if taken[key] > MAX_PER_SERIES or len(feed.rows) >= MAX_ROWS:
            feed.capped += 1
            continue
        feed.rows.append(row)
    return feed


def _order(entry: Event) -> tuple[str, str]:
    try:
        return (str(entry.start), str(entry.get('UID', '')))
    except (IncompleteComponent, InvalidCalendar):
        return ('', '')
