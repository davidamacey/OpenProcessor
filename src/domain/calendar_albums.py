"""The album of a calendar entry: the window it reads and the limits of its suggestions.

Pure: no database, no clock. An album's window is the entry's matching window (:func:`window_of`) widened,
because a person takes photos before they set off and after the entry ends: a timed entry from
:data:`ALBUM_LEAD` before its start to :data:`ALBUM_TAIL` after its end, an all-day entry from 00:00 of its
first day to :data:`ALL_DAY_TAIL` into the day after its last. Both ends are wall clocks of the entry's zone
(a photo's ``taken_local`` is a wall clock too). The score of a match keeps its own, narrower window.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.domain.calendar_events import zone_of
from src.domain.calendar_matching import window_of
from src.domain.library_rules import conditions


if TYPE_CHECKING:
    from collections.abc import Mapping

DURING: Final = 'during'
"""The operator of the rule field ``calendar_event`` whose value is the entries an album follows."""
ALBUM_LEAD: Final = dt.timedelta(hours=2)
"""How long before a timed entry's start its album begins."""
ALBUM_TAIL: Final = dt.timedelta(hours=4)
"""How long after a timed entry's end its album ends."""
ALL_DAY_TAIL: Final = dt.timedelta(hours=4)
"""How far into the day after an all-day entry's last day its album reaches."""
MIN_ALBUM_PHOTOS: Final = 8
"""The photos an entry's window must hold before the entry is suggested as an album."""
DEFAULT_AUTO_ALBUM_PHOTOS: Final = 20
"""The photos the "save albums for me" switch of a calendar starts at; the screen pre-fills it."""
MAX_SUGGESTED: Final = 50
"""The most suggested albums that exist at once."""
MAX_TITLE_CHARS: Final = 80
"""The longest album title taken from an entry's summary."""


class EntryTimes(Protocol):
    """The fields of a calendar entry that make its window."""

    @property
    def start_at(self) -> dt.datetime | None: ...
    @property
    def end_at(self) -> dt.datetime | None: ...
    @property
    def start_date(self) -> dt.date | None: ...
    @property
    def end_date(self) -> dt.date | None: ...
    @property
    def time_zone(self) -> str: ...


def album_window(entry: EntryTimes) -> tuple[dt.datetime, dt.datetime] | None:
    """The wall-clock ``[lo, hi)`` of an entry's album, or ``None`` for an entry with no start.

    A timed entry's window is :func:`window_of` (its zone's wall clock, an hour when it has no end) from
    :data:`ALBUM_LEAD` earlier to :data:`ALBUM_TAIL` later; an all-day entry's is its first day at 00:00 to
    :data:`ALL_DAY_TAIL` after the midnight that ends its last day.
    """
    base = window_of(
        entry.start_at, entry.end_at, entry.start_date, entry.end_date, entry.time_zone
    )
    if base is None:
        return None
    lo, hi = base
    if entry.start_date is not None:
        return lo, hi + ALL_DAY_TAIL
    return lo - ALBUM_LEAD, hi + ALBUM_TAIL


def title_of(summary: str, lo: dt.datetime) -> str:
    """An album's title from its entry's summary, at most :data:`MAX_TITLE_CHARS` characters; the day the
    album begins when the summary is empty."""
    return summary.strip()[:MAX_TITLE_CHARS] or lo.date().isoformat()


def during_rule(entry_id: str) -> dict[str, Any]:
    """The stored rule of the album of the entry ``entry_id`` (its public id)."""
    return {
        'match': 'all',
        'rules': [{'field': 'calendar_event', 'op': DURING, 'value': [entry_id]}],
    }


def has_started(entry: EntryTimes, now: dt.datetime) -> bool:
    """Whether the entry starts at or before ``now`` (an instant): a timed entry by its instant, an all-day
    entry by its date in its own zone. Started, not ended: an entry whose photos all arrive during the trip
    must not wait for its end to be looked at."""
    if entry.start_at is not None:
        return entry.start_at <= now
    if entry.start_date is not None:
        return entry.start_date <= now.astimezone(zone_of(entry.time_zone)).date()
    return False


def count_cap(auto_min_photos: int | None) -> int:
    """How many photos of an entry's window are worth counting: enough to tell whether it reaches the
    suggestion minimum and, when its source saves albums by itself, that threshold."""
    return max(MIN_ALBUM_PHOTOS, auto_min_photos or 0)


def state_for(photos: int, auto_min_photos: int | None) -> str | None:
    """The state a new album of an entry holding ``photos`` gets: ``None`` under :data:`MIN_ALBUM_PHOTOS`,
    ``saved`` when its source's threshold is set and reached, else ``suggested``."""
    if photos < MIN_ALBUM_PHOTOS:
        return None
    if auto_min_photos is not None and photos >= auto_min_photos:
        return 'saved'
    return 'suggested'


def during_entries(rule: Mapping[str, Any]) -> list[str]:
    """The canonical public ids of the entries a valid ``rule`` follows (its ``during`` conditions), in order,
    each once; a value that is not an id is left out (the compiler refuses it by name)."""
    out: dict[str, None] = {}
    for item in conditions(rule):
        if (
            item['field'] == 'calendar_event'
            and item['op'] == DURING
            and isinstance(item['value'], list)
        ):
            for value in item['value']:
                try:
                    out[str(uuid.UUID(str(value)))] = None
                except ValueError:
                    continue
    return list(out)


def frozen_rule(lo: dt.datetime, hi: dt.datetime) -> dict[str, Any]:
    """The rule an album keeps once its entry is gone: the photos taken from ``lo`` to just before ``hi``
    (the rule field ``taken_at`` is inclusive at both ends, an album's window is not)."""
    last = hi - dt.timedelta(microseconds=1)
    return {
        'match': 'all',
        'rules': [
            {
                'field': 'taken_at',
                'op': 'between',
                'value': [
                    lo.isoformat(timespec='microseconds'),
                    last.isoformat(timespec='microseconds'),
                ],
            }
        ],
    }
