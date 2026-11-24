"""A Google Calendar entry as the row ``calendar_events`` stores.

Only the fields the library keeps are read from the entry (``summary``, ``location``, ``start``, ``end``,
``recurrence``, ``recurringEventId``, ``originalStartTime``, ``eventType``, ``status``, ``visibility``,
``updated``, and ``description`` only when the library setting allows it). Attendees, organiser, creator,
conference data, attachments and links are never read, whatever the answer holds
(https://developers.google.com/workspace/calendar/api/v3/reference/events).

A cancelled entry is a delete, an occurrence of a recurring entry included. Occurrences are not made here:
Google lists them (``events.instances``) and each is stored as an entry of its own, with ``recurringEventId``
and ``originalStartTime``; the recurring entry itself is stored with its ``recurrence`` lines and is not
listed.

Pure: no database, no network.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


UTC = dt.UTC
CANCELLED = 'cancelled'
FIELDS = (
    'id,status,summary,location,start,end,recurrence,recurringEventId,originalStartTime,'
    'eventType,visibility,updated'
)
"""The ``fields`` of an entry the sync asks Google for (``description`` is added when it is kept)."""


@dataclass(frozen=True)
class Change:
    """One entry of a sync page: ``row`` is the columns to upsert, or ``None`` to delete the entry."""

    external_id: str
    row: dict[str, Any] | None


def zone_of(name: str) -> ZoneInfo:
    """The zone ``name``, or UTC when it is not one the system knows."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return ZoneInfo('UTC')


def original_key(day: dt.date) -> dt.datetime:
    """The ``original_start`` an all-day occurrence of ``day`` is stored under: midnight UTC of the date."""
    return dt.datetime.combine(day, dt.time.min, tzinfo=UTC)


def _instant(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value).astimezone(UTC)


def _when(point: Any) -> tuple[dt.datetime | None, dt.date | None, str | None]:
    """``(instant, date, time_zone)`` of a start or end: a timed one has an instant, an all-day one a date."""
    if not isinstance(point, dict):
        return None, None, None
    zone = point.get('timeZone')
    if 'dateTime' in point:
        return _instant(point['dateTime']), None, zone
    if 'date' in point:
        return None, dt.date.fromisoformat(point['date']), zone
    return None, None, zone


def _original(point: Any) -> dt.datetime | None:
    instant, day, _ = _when(point)
    if instant is not None:
        return instant
    return None if day is None else original_key(day)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _lines(value: Any) -> list[str] | None:
    if isinstance(value, list):
        kept = [v for v in value if isinstance(v, str) and v]
        return kept or None
    return None


def change_of(
    item: dict[str, Any], source_time_zone: str, *, keep_description: bool, now: dt.datetime
) -> Change | None:
    """The change one entry of a page asks for, or ``None`` for an entry with no id."""
    external_id = _text(item.get('id'))
    if external_id is None:
        return None
    status = _text(item.get('status')) or 'confirmed'
    if status == CANCELLED:
        return Change(external_id, None)
    start_at, start_date, zone = _when(item.get('start'))
    end_at, end_date, _ = _when(item.get('end'))
    updated = _text(item.get('updated'))
    row: dict[str, Any] = {
        'external_id': external_id,
        'recurring_event_id': _text(item.get('recurringEventId')),
        'original_start': _original(item.get('originalStartTime')),
        'recurrence': _lines(item.get('recurrence')),
        'summary': _text(item.get('summary')) or '',
        'description': _text(item.get('description')) if keep_description else None,
        'location_text': _text(item.get('location')),
        'start_at': start_at,
        'end_at': end_at,
        'start_date': start_date,
        'end_date': end_date,
        'time_zone': zone or source_time_zone,
        'event_type': _text(item.get('eventType')) or 'default',
        'status': status,
        'visibility': _text(item.get('visibility')) or 'default',
        'updated_at': _instant(updated) if updated else now,
    }
    return Change(external_id, row)
