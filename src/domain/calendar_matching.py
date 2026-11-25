"""When a calendar entry owns an event of the library: its window, the share of the photos inside it, and the score.

Pure: no database, no clock. An entry owns an event when at least :data:`MIN_SHARE_PERCENT` of the event's photos were
taken inside the entry's window. An all-day entry's window is its local days in the entry's own time zone; a
timed entry's is its start to its end (an hour when it has no end), read as the wall clock of the entry's zone,
because a photo's ``taken_local`` is a wall clock too. When one of the event's place names is also a word of the
entry's place text, the score is higher. The result is only ever a suggestion a person accepts.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass
from typing import Final

from src.domain.calendar_events import zone_of


MIN_SHARE_PERCENT: Final = 60
"""Whole percent, so a share of exactly 60 percent is decided in integers."""
SKIPPED_TYPES: Final = frozenset({'focusTime', 'outOfOffice', 'workingLocation'})
"""Google entry types that say where or how a person works, never what happened (they own no event)."""
MAX_EVENT_DAYS: Final = 45
"""An event or trip longer than this is not a candidate: an entry that short cannot hold most of its photos."""
NO_END: Final = dt.timedelta(hours=1)
SHARE_WEIGHT: Final = 0.85
PLACE_BONUS: Final = 0.15
MIN_PLACE_CHARS: Final = 3
TIME_LABEL: Final = 'Photos inside the entry'
PLACE_LABEL: Final = 'Place agrees'
_WORD: Final = re.compile(r'\w+', re.UNICODE)


@dataclass(frozen=True)
class Scored:
    score: float
    reasons: list[dict[str, str]]


def window_of(
    start_at: dt.datetime | None,
    end_at: dt.datetime | None,
    start_date: dt.date | None,
    end_date: dt.date | None,
    time_zone: str,
) -> tuple[dt.datetime, dt.datetime] | None:
    """The ``[lo, hi)`` wall-clock window of an entry, or ``None`` for an entry with no start."""
    if start_date is not None:
        last = end_date if end_date is not None and end_date > start_date else None
        stop = last or start_date + dt.timedelta(days=1)
        return (
            dt.datetime.combine(start_date, dt.time.min),
            dt.datetime.combine(stop, dt.time.min),
        )
    if start_at is None:
        return None
    zone = zone_of(time_zone)
    lo = start_at.astimezone(zone).replace(tzinfo=None)
    hi = end_at.astimezone(zone).replace(tzinfo=None) if end_at is not None else lo
    return (lo, hi) if hi > lo else (lo, lo + NO_END)


def _fold(text: str) -> str:
    plain = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    return ' '.join(_WORD.findall(plain.casefold()))


def place_agrees(location_text: str | None, place_label: str | None) -> str | None:
    """The first name of the event's place label (``Sintra, Portugal`` is two names) that is a whole word or
    phrase of the entry's place text, as the label spells it; ``None`` when none is."""
    if not location_text or not place_label:
        return None
    where = f' {_fold(location_text)} '
    for name in place_label.split(','):
        folded = _fold(name)
        if len(folded) >= MIN_PLACE_CHARS and f' {folded} ' in where:
            return name.strip()
    return None


def score_of(inside: int, total: int, place: str | None) -> Scored | None:
    """The score of an entry for an event with ``inside`` of its ``total`` photos in the window, or ``None``
    when the share is under :data:`MIN_SHARE_PERCENT`."""
    if total <= 0 or inside * 100 < total * MIN_SHARE_PERCENT:
        return None
    share = inside / total
    reasons = [{'label': TIME_LABEL, 'value': f'{round(share * 100)}%'}]
    bonus = 0.0
    if place is not None:
        reasons.append({'label': PLACE_LABEL, 'value': place})
        bonus = PLACE_BONUS
    return Scored(round(min(1.0, share * SHARE_WEIGHT + bonus), 4), reasons)
