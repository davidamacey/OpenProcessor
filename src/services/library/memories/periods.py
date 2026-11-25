"""The memory kind ``period``: a full calendar month or year of the library's dates.

A month or a year is *full* when the library has photos from before it began (the first month of the
library is a part month, whatever its photo count) and it ended before today. It is offered when its
eligible photos reach ``period_min_photos_month`` or ``period_min_photos_year``; the newest first, and
at most ``period_max_suggested`` period memories wait in the state ``suggested`` at once.
"""

from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping


@dataclass(frozen=True)
class Period:
    unit: str
    start: dt.date
    end: dt.date
    n: int


def full_periods(
    counts: Mapping[tuple[int, int], int],
    first: dt.date,
    today: dt.date,
    *,
    min_month: int,
    min_year: int,
) -> list[Period]:
    """The months and years of ``counts`` (eligible photos by ``(year, month)``) that are full and big
    enough, newest first (a year before its months, so a year and its months sit apart in time order)."""
    found: list[Period] = []
    for (year, month), n in counts.items():
        begins = dt.date(year, month, 1)
        ends = dt.date(year, month, calendar.monthrange(year, month)[1])
        if begins > first.replace(day=1) and ends < today and n >= min_month:
            found.append(Period('month', begins, ends, n))
    per_year: dict[int, int] = {}
    for (year, _month), n in counts.items():
        per_year[year] = per_year.get(year, 0) + n
    for year, n in per_year.items():
        if year > first.year and year < today.year and n >= min_year:
            found.append(Period('year', dt.date(year, 1, 1), dt.date(year, 12, 31), n))
    return sorted(found, key=lambda p: (p.start, p.unit == 'year'), reverse=True)


def to_offer(
    found: list[Period],
    existing: Collection[tuple[dt.date, dt.date]],
    *,
    max_suggested: int,
    n_suggested: int,
) -> list[Period]:
    """The periods of ``found`` (newest first) to make now: none that already has a memory in any state
    (``existing`` holds their ``(start, end)``, so a dismissed one never comes back), and no more than
    the cap leaves room for while ``n_suggested`` are waiting."""
    free = max(max_suggested - n_suggested, 0)
    return [p for p in found if (p.start, p.end) not in existing][:free]
