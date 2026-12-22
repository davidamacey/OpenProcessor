"""What every candidate maker shares: the candidate and the build context it reads, the bounds of a
pool, and the small helpers that turn dates into the facts a title and a score need.

Split from ``candidates.py`` so the makers of the other files (``kinds_more.py``, ``themes.py``) can import
them while ``candidates.py`` registers those makers in :data:`~src.services.library.memories.candidates.PRODUCERS`.

A candidate names where its photos are read from (an event or trip entity, date ranges, a person, or the
photos of a meaning narrowed to one person or place) and carries the facts a title and a score need.
``subject`` is its stable identity inside its kind (a trip's entity key, a date range, a person), the key a
rebuild finds the stored memory by.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.ext.asyncio import AsyncSession

from src.domain.place_names import PlaceNames


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.domain.photo_look import LookModel
    from src.schemas.curation.memories_profile import MemoriesProfileBody
    from src.services.library.event_graph_facts import GraphFacts
    from src.services.library.memories.eligibility import Eligibility

PAGE: Final = 500
MAX_POOL: Final = 5_000
"""The most eligible photos one candidate's pool holds."""
ANNIVERSARY_DAYS: Final = 14
RECURRING_KINDS: Final = ('on_this_day', 'tradition')
"""The kinds whose period is a week or day that comes back each year; their facts carry ``years``."""
ENTITY_KINDS: Final = ('trip', 'event')
"""The memory kinds made from one event or trip entity; ``Candidate.entity_key`` of these names it."""


@dataclass(frozen=True)
class BuildContext:
    """What a producer reads: the bound library, its profile, today, and the eligibility as the rules
    stand now. The session is inside ``project_tx``."""

    project: Any
    profile: MemoriesProfileBody
    today: dt.date
    eligibility: Eligibility
    look: LookModel | None = None
    """The look-score model of the library's frame space; ``None`` when its text tower cannot be reached."""
    names: PlaceNames = field(default_factory=PlaceNames)
    """What of a place a candidate may carry into its title, under the location policy."""


@dataclass(frozen=True)
class Scope:
    """A theme memory narrowed to the photos of one person (``person_key``) or one place (``place``, a
    ``place`` filter value such as ``country:PT``)."""

    kind: str
    person_key: int | None = None
    place: str | None = None


@dataclass(frozen=True)
class Candidate:
    """One memory that could be made. ``entity_key`` (an event, a trip or a meaning), ``ranges`` (local
    date ranges) or ``person_key`` says where the photos are read from; ``scope`` narrows the photos of
    ``entity_key`` (a meaning) to a person or a place; ``facts`` feeds the title (``month``, ``year``,
    ``days``, ``place``, ``n``, ...)."""

    kind: str
    subject: str
    period_start: dt.date
    period_end: dt.date
    n_eligible: int
    facts: Mapping[str, Any] = field(default_factory=dict)
    entity_key: int | None = None
    joined: tuple[int, ...] = ()
    """The further events an event memory holds besides ``entity_key`` (consecutive days of a stay)."""
    ranges: tuple[tuple[dt.datetime, dt.datetime], ...] = ()
    photo_keys: tuple[int, ...] = ()
    """The pool itself, for a candidate whose photos no date range or entity names (the rediscovered ones)."""
    featured_entities: tuple[int, ...] | None = None
    """A month memory's standout events (empty for a month with none): its photos are what the month is chosen
    from, with the best of the rest. ``None``: no such narrowing (every other kind, and a year)."""
    person_key: int | None = None
    group_key: int | None = None
    """The social group a ``group`` memory is made of."""
    members: tuple[int, ...] = ()
    """The persons of that group: the named ones title the memory."""
    about_persons: tuple[int, ...] = ()
    """The persons a memory is about besides ``person_key`` (a birthday's person)."""
    holiday_key: str | None = None
    """The key of the holiday a ``holiday`` memory is for (:func:`~src.domain.graph_occasions.holiday_key`)."""
    graph: GraphFacts | None = None
    """What the knowledge graph says of the event or events of an event memory."""
    about_event: int | None = None
    """The event a ``last_seen`` memory is about (its photos are the person's at that event)."""
    scope: Scope | None = None
    away_days: frozenset[dt.date] | None = None
    """The local days a trip was away from home (the days of its events that are away): a trip holds the
    photos of those days only. ``None`` for every other candidate."""
    away_from_home: bool = False
    occasion: float = 0.0
    years_ago: int | None = None


Producer = Callable[[AsyncSession, BuildContext], Awaitable[list[Candidate]]]


def midnight(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time.min)


def span_facts(start: dt.date, end: dt.date, place: str | None = None) -> dict[str, Any]:
    """The facts every title can use: the day, month and year of the start, the days of the span, the
    place. The day tells apart two events of one month that have no place."""
    out: dict[str, Any] = {
        'day': start.day,
        'month': start.month,
        'year': start.year,
        'days': (end - start).days + 1,
    }
    if place:
        out['place'] = place
    return out


def anniversary_years(end: dt.date, today: dt.date) -> int | None:
    """The whole years since ``end`` when today is within two weeks of its anniversary."""
    years = round((today - end).days / 365.25)
    if years < 1:
        return None
    try:
        mark = end.replace(year=end.year + years)
    except ValueError:
        mark = end.replace(year=end.year + years, day=28)
    return years if abs((today - mark).days) <= ANNIVERSARY_DAYS else None


def on_this_day_window(
    today: dt.date, years: Sequence[int], days: int
) -> tuple[dt.date, dt.date, int]:
    """The dates the newest of ``years`` held this week (``days`` either side of today's date in that
    year) and how many whole years ago that was: where the photos of an on-this-day memory were taken."""
    newest = max(years)
    try:
        centre = today.replace(year=newest)
    except ValueError:  # 29 February in a common year
        centre = today.replace(year=newest, day=28)
    return centre - dt.timedelta(days=days), centre + dt.timedelta(days=days), today.year - newest
