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
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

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
PEOPLE_BONUS: Final = 0.10
MIN_NAME_CHARS: Final = 3
TIME_LABEL: Final = 'Photos inside the entry'
PLACE_LABEL: Final = 'Place agrees'
PEOPLE_LABEL: Final = 'Named in the title'
TRUST_MIN_DECISIONS: Final = 10
"""Decisions by the person on one calendar's matches before it is offered anything."""
TRUST_DISABLE_AT: Final = 0.2
TRUST_AUTO_AT: Final = 0.9
DEFAULT_AUTO_ACCEPT_SCORE: Final = 0.85
"""The score limit that taking the ``auto_accept`` offer sets."""
_WORD: Final = re.compile(r'\w+', re.UNICODE)

TrustOffer = Literal['disable', 'auto_accept']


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


def _words(text: str) -> list[str]:
    """The whole words of ``text`` without case or accents; letters of any script are kept."""
    decomposed = unicodedata.normalize('NFKD', text)
    plain = ''.join(c for c in decomposed if not unicodedata.combining(c))
    return _WORD.findall(plain.casefold())


def _fold(text: str) -> str:
    return ' '.join(_words(text))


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


def reasons_within(
    reasons: Sequence[dict[str, str]], place_label: str | None
) -> list[dict[str, str]]:
    """``reasons`` without a place reason whose name the event's label no longer holds (``None``: no label, so no
    place reason)."""
    names = {name.strip() for name in (place_label or '').split(',')}
    return [r for r in reasons if r['label'] != PLACE_LABEL or r['value'] in names]


class NameIndex:
    """The name words of a library's named people, folded once, so an entry's title is read against all of
    them by its own words (a person is a candidate only when the title holds their first word)."""

    def __init__(self, names: Mapping[int, str]) -> None:
        self._words: dict[int, tuple[str, ...]] = {}
        self._by_first: defaultdict[str, list[int]] = defaultdict(list)
        for key, name in names.items():
            words = tuple(_words(name))
            if words and all(len(w) >= MIN_NAME_CHARS for w in words):
                self._words[key] = words
                self._by_first[words[0]].append(key)

    def named_in(self, title_words: frozenset[str]) -> list[int]:
        found = [
            key
            for first in title_words
            for key in self._by_first.get(first, ())
            if title_words.issuperset(self._words[key])
        ]
        return sorted(found)


def names_in(summary: str, names: NameIndex) -> list[int]:
    """The keys of the people whose every name word (each at least :data:`MIN_NAME_CHARS` characters) is a
    whole word of ``summary``, ignoring case and accents: ``Visit Grandma Rosa`` names ``Rosa`` and
    ``Grandma Rosa``, never ``Ros``."""
    return names.named_in(frozenset(_words(summary)))


def score_of(
    inside: int, total: int, place: str | None, people: int = 0, named: int = 0
) -> Scored | None:
    """The score of an entry for an event with ``inside`` of its ``total`` photos in the window, or ``None``
    when the share is under :data:`MIN_SHARE_PERCENT``. ``people`` of the ``named`` people of the entry's
    title who are on a photo inside the window add :data:`PEOPLE_BONUS` once; the reason holds the counts,
    never a name."""
    if total <= 0 or inside * 100 < total * MIN_SHARE_PERCENT:
        return None
    share = inside / total
    reasons = [{'label': TIME_LABEL, 'value': f'{round(share * 100)}%'}]
    bonus = 0.0
    if place is not None:
        reasons.append({'label': PLACE_LABEL, 'value': place})
        bonus = PLACE_BONUS
    if people > 0:
        reasons.append(
            {
                'label': PEOPLE_LABEL,
                'value': f'{people} of {named} named in the title are in the photos',
            }
        )
        bonus += PEOPLE_BONUS
    return Scored(round(min(1.0, share * SHARE_WEIGHT + bonus), 4), reasons)


def trust_offer(accepted: int, rejected: int, dismissed: str | None) -> TrustOffer | None:
    """What a calendar is offered from the person's own decisions: ``disable`` when they nearly always
    rejected, ``auto_accept`` when they nearly always accepted, and nothing under
    :data:`TRUST_MIN_DECISIONS` or for an offer they already dismissed (the other one can still come)."""
    decided = accepted + rejected
    if decided < TRUST_MIN_DECISIONS:
        return None
    rate = accepted / decided
    offer: TrustOffer
    if rate <= TRUST_DISABLE_AT:
        offer = 'disable'
    elif rate >= TRUST_AUTO_AT:
        offer = 'auto_accept'
    else:
        return None
    return None if offer == dismissed else offer
