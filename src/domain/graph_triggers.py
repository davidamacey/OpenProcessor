"""The rules behind the graph's standout terms and memory kinds (``docs/design/photo_library/knowledge_graph_plan.md``
sections 8.1 and 8.2). Pure: facts the graph holds in, a term or a yes/no out.

* *First visit* (``first``): the event is the first ever at a country other than home's (1.0), or at a town more than
  ``TRIP_KM`` from home (0.6). It needs a home, and a position known by a photo or an estimate: a place known only by
  the camera's clock is no first visit, because no place name stands behind it.
* *Reunion* (``reunion``): a person or group is together again after at least ``max(floor, 3 * usual gap)`` days.
* *Group* (``group``): members present at the event over three, at most one.
* *Occasion* (``occasion``): 1.0 for a holiday or a present person's birthday, 0.5 for an eve.
* *Last seen*: today is within a week of the anniversary of the last event a person was at.
"""

from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.country_names import country_name
from src.domain.library_events import haversine_km
from src.domain.place_keys import parse_place_key


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.graph_model import HomeModel

FIRST_COUNTRY: Final = 1.0
FIRST_LOCALITY: Final = 0.6
KNOWN_BASES: Final = ('located', 'estimated')
"""The ways a position is known that a place name may stand on."""
USUAL_GAPS: Final = 3
"""A reunion needs this many usual gaps between a person's days together."""
LAST_SEEN_LONG_AGO_DAYS: Final = 365
LAST_SEEN_WINDOW_DAYS: Final = 7
"""A last-time-with memory needs the person's last event to be at least a year back, and is offered within a week of
its anniversary (the numbers of Ente's ``LastTimeYouSawThem``, ``rust/crates/photos/src/memories/people.rs``)."""
GROUP_FULL: Final = 3
"""The group term is full at this many members at the event."""


@dataclass(frozen=True)
class PlaceSight:
    """A place an event is at, or one above it (``within``): the kind and key, the name the graph holds, the first day
    an event was there, its centre, and how the event's position was known."""

    kind: str
    key: str
    name: str | None
    first_seen: dt.date | None
    centre: tuple[float, float] | None
    basis: str | None


@dataclass(frozen=True)
class FirstPlace:
    """A first visit: the term (1.0 or 0.6), the place's name and how the position was known."""

    term: float
    name: str
    basis: str


def _country_code(key: str) -> str | None:
    try:
        return parse_place_key(key).country
    except ValueError:
        return None


def first_place(
    day: dt.date, sights: Sequence[PlaceSight], home: HomeModel | None, trip_km: float
) -> FirstPlace | None:
    """The first visit of the event that starts on ``day``, read from the places it is at (each with the places
    above it), or ``None``. The stronger rule wins: a country other than home's, then a town far from home."""
    if home is None:
        return None
    known = [s for s in sights if s.basis in KNOWN_BASES and s.first_seen == day]
    home_centre = home.at(day)
    best: FirstPlace | None = None
    for s in known:
        found: FirstPlace | None = None
        code = _country_code(s.key) if s.kind == 'country' else None
        if code is not None and home.country_code is not None and code != home.country_code:
            found = FirstPlace(FIRST_COUNTRY, country_name(code), str(s.basis))
        elif (
            s.kind == 'locality'
            and s.name
            and s.centre is not None
            and home_centre is not None
            and haversine_km(s.centre, home_centre) > trip_km
        ):
            found = FirstPlace(FIRST_LOCALITY, s.name, str(s.basis))
        if found is not None and (best is None or found.term > best.term):
            best = found
    return best


def reunited(gap_days: float, median_gap_days: float | None, floor_days: int) -> bool:
    """Whether ``gap_days`` since the last time together is long enough: at least ``floor_days``, and at least three
    times the usual gap (``median_gap_days``, ``None`` when there is no history to take one from)."""
    needed = (
        floor_days if median_gap_days is None else max(floor_days, USUAL_GAPS * median_gap_days)
    )
    return gap_days >= needed


def group_term(weight: float, member_count: int) -> float:
    """``members present / 3`` at most 1, where ``weight`` is the share of the group's members present."""
    return min(1.0, round(weight * member_count) / GROUP_FULL)


def occasion_term(rows: Sequence[tuple[str, float]]) -> float:
    """The strongest of ``(relation, weight)`` rows of an event: a birthday is a full term, a holiday its weight."""
    return max(
        (1.0 if relation == 'birthday_of' else weight for relation, weight in rows), default=0.0
    )


def _mark(day: dt.date, year: int) -> dt.date:
    if (day.month, day.day) == (2, 29):
        return dt.date(year, 2, 29 if calendar.isleap(year) else 28)
    return day.replace(year=year)


def near_anniversary(last: dt.date, today: dt.date, window_days: int) -> bool:
    """Whether ``today`` is within ``window_days`` of an anniversary of ``last`` (the year before, of and after
    today's, never the year of ``last`` itself)."""
    return any(
        year > last.year and abs((today - _mark(last, year)).days) <= window_days
        for year in (today.year - 1, today.year, today.year + 1)
    )
