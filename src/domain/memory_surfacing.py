"""The daily pick's rules: why a stored memory is shown today, and its score for the day.

The build stores every memory the library can make (``memory_details``, with the terms of its score at
build time); the daily pick (:mod:`src.services.library.memories.surfacing`) chooses which of them to show
on a day. This module decides, for one memory and one day, the reason it is shown (or that it is not) and the
terms of its score that depend on the day: the anniversary, the occasion and the fade. Everything else of the
score stays as the build stored it.

``MemoryFacts.years_ago`` is the whole years since the memory's period when today is within two weeks of its
anniversary (:func:`src.services.library.memories.candidate_types.anniversary_years`); the caller computes
it, because this module imports nothing of the services.

Pure: no database, no clock.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.memory_scoring import GAINS, anniversary, recently_shown
from src.domain.memory_stage import READY


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

NEAR_DAYS: Final = 1
"""A birthday or a holiday is an occasion this many days either side of its date in an earlier year."""
RECENT_CALENDAR_DAYS: Final = 30
"""A calendar memory that ended this recently, and was never shown, is an occasion."""
DAYS_PER_YEAR: Final = 365.25
_PERIOD_KINDS: Final = frozenset({'period'})
_DATED_KINDS: Final = frozenset({'birthday', 'holiday'})
_OWN_KINDS: Final = frozenset({'rediscover', 'tradition'})
_TERMS: Final = (*GAINS, 'recently_shown', 'show_less')
_NO_TERMS: Final = dict.fromkeys(_TERMS, 0.0)
_DECEMBER, _JANUARY = 12, 1
_FEBRUARY, _LEAP_DAY = 2, 29


@dataclass(frozen=True)
class SurfaceRules:
    """The numbers of ``memories_profile`` the day's rules read."""

    anniversary_years: Sequence[int]
    shown_days: int
    year_in_review_from: str
    """``MM-DD``."""
    year_in_review_to: str
    """``MM-DD``, of the following year when it is before ``year_in_review_from``."""


@dataclass(frozen=True)
class MemoryFacts:
    """What the day's rules need of one stored memory."""

    entity_key: int
    kind: str
    period_start: dt.date
    period_end: dt.date
    stage: str
    state: str
    terms: Mapping[str, float] | None
    """The stored terms of the score (``memory_details.score_terms``); ``None`` for a memory built before they
    were stored."""
    last_surfaced: dt.date | None
    years_ago: int | None


@dataclass(frozen=True)
class Reason:
    """Why a memory is shown: one of the closed list of ``memory_surfaced.reason``, and the years back when
    the reason is about a date in an earlier year."""

    kind: str
    years: int | None


def _month_day(text: str) -> tuple[int, int]:
    month, day = text.split('-')
    return int(month), int(day)


def _wraps(from_: str, to: str) -> bool:
    return _month_day(from_) > _month_day(to)


def in_year_review_window(today: dt.date, from_: str, to: str) -> bool:
    """Whether ``today`` lies in the window from ``from_`` to ``to`` (``MM-DD``), which crosses the new year
    when ``to`` is before ``from_`` (20 December to 6 January)."""
    now = (today.month, today.day)
    start, end = _month_day(from_), _month_day(to)
    if _wraps(from_, to):
        return now >= start or now <= end
    return start <= now <= end


def review_year(today: dt.date, from_: str, to: str) -> int:
    """The year a review offered on ``today`` looks at: the year ending (in the December part of a window
    that crosses the new year) or the one that just ended."""
    if _wraps(from_, to) and (today.month, today.day) >= _month_day(from_):
        return today.year
    return today.year - 1


def _project(day: dt.date, year: int) -> dt.date:
    try:
        return day.replace(year=year)
    except ValueError:  # 29 February in a common year
        return day.replace(year=year, day=_LEAP_DAY - 1)


def _middle(start: dt.date, end: dt.date) -> dt.date:
    return start + (end - start) / 2


def _years_back(today: dt.date, day: dt.date) -> int:
    return max(1, round((today - day).days / DAYS_PER_YEAR))


def _near_in_an_earlier_year(day: dt.date, today: dt.date) -> bool:
    return any(
        abs((today - _project(day, year)).days) <= NEAR_DAYS
        for year in (today.year - 1, today.year, today.year + 1)
        if year != day.year
    )


def _occasion(row: MemoryFacts, today: dt.date) -> Reason | None:
    if row.kind in _DATED_KINDS:
        day = _middle(row.period_start, row.period_end)
        if _near_in_an_earlier_year(day, today):
            return Reason('occasion', _years_back(today, day))
    elif (row.kind == 'on_this_day' and _middle(row.period_start, row.period_end) == today) or (
        row.kind == 'calendar'
        and row.last_surfaced is None
        and 0 <= (today - row.period_end).days <= RECENT_CALENDAR_DAYS
    ):
        return Reason('occasion', None)
    return None


def _is_year(row: MemoryFacts, year: int) -> bool:
    return (
        row.kind in _PERIOD_KINDS
        and row.period_start == dt.date(year, 1, 1)
        and row.period_end == dt.date(year, 12, 31)
    )


def reason_today(row: MemoryFacts, today: dt.date, rules: SurfaceRules) -> Reason | None:
    """Why ``row`` is shown on ``today``, or ``None`` when it is not a candidate for the day.

    A draft and a dismissed memory have no reason. In order: the year in review (the full-year ``period``
    memory of the year reviewed, inside the window); a birthday, a holiday, today's "on this day" or a
    calendar memory that ended lately and was never shown (an occasion); the memory's anniversary (a year of
    ``lifecycle.anniversary_years``); a ``rediscover`` or ``tradition`` memory never shown or near its date;
    else ``new`` for a memory never shown. Whether the memory was shown in the last ``shown_days`` is the
    caller's to exclude; this function never sees such a memory.
    """
    if row.stage != READY or row.state == 'dismissed':
        return None
    start, end = rules.year_in_review_from, rules.year_in_review_to
    if in_year_review_window(today, start, end) and _is_year(row, review_year(today, start, end)):
        return Reason('year_in_review', None)
    occasion = _occasion(row, today)
    if occasion is not None:
        return occasion
    if row.years_ago is not None and row.years_ago in rules.anniversary_years:
        return Reason('anniversary', row.years_ago)
    if row.kind in _OWN_KINDS:
        if row.last_surfaced is None or row.years_ago is not None:
            return Reason(row.kind, row.years_ago)
        return None
    return Reason('new', None) if row.last_surfaced is None else None


def day_terms(
    row: MemoryFacts, today: dt.date, dismissed_of_kind: int, rules: SurfaceRules
) -> dict[str, float]:
    """The stored terms of the score with the three that depend on the day recomputed: ``anniversary`` from
    the profile's years, ``occasion`` (1 when today's reason is an occasion), and ``recently_shown``, which
    fades over ``shown_days`` from the last surfacing (never from when the person looked at the list)."""
    terms = {**_NO_TERMS, **(row.terms or {})}
    reason = reason_today(row, today, rules)
    terms['anniversary'] = anniversary(row.years_ago, rules.anniversary_years)
    terms['occasion'] = 1.0 if reason is not None and reason.kind == 'occasion' else 0.0
    days = None if row.last_surfaced is None else (today - row.last_surfaced).days
    terms['recently_shown'] = recently_shown(days, dismissed_of_kind, rules.shown_days)
    return terms
