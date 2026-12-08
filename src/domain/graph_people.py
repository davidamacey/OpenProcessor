"""Presence and co-presence of persons, the first two stages of the memories knowledge graph
(``docs/design/photo_library/knowledge_graph_plan.md`` section 7.5). Pure: rows in, wanted relations out.

*Presence* (``present_at``): a person is present at an event when an owning face of theirs is in at least
``min_photos`` of the event's shown photos; the weight is the share of the shown photos they are in. A person under a
``block`` or ``hide`` rule is not a presence node (section 11).

*Co-presence* (``with``): for two persons present at the same events,

    w(a, b) = sum over shared events of 2^(-age_days / half_life_days) * 1 / log2(1 + n_people)
              * (1 + together_bonus * [a and b are in one photo of the event])

with a person under a show-less rule counting :data:`~src.domain.library_visibility.SHOW_LESS_WEIGHT` as much. A
symmetric relation is stored in both directions.

*Importance* is one rule, :func:`is_important`: the persons the triggers and the person memories care about.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING, Final

from src.domain.graph_model import Relation
from src.domain.library_visibility import SHOW_LESS_WEIGHT


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Mapping

PRESENT_AT: Final = 'present_at'
WITH: Final = 'with'


@dataclass(frozen=True)
class PresenceRow:
    """One shown photo of an event with the persons that own a face in it. ``photo_key`` is ``None`` for an event
    none of whose shown photos holds such a face (the event is still read, so its stored rows are diffed)."""

    event_key: int
    start_local: dt.datetime
    end_local: dt.datetime
    n_shown: int | None
    photo_key: int | None
    persons: tuple[int, ...]


@dataclass(frozen=True)
class EventPresence:
    """Who is present at one event: the photos each present person is in, and for each pair of present persons
    (lower key first) the photos both are in."""

    event_key: int
    start_local: dt.datetime
    end_local: dt.datetime
    n_shown: int
    photos: Mapping[int, int]
    together: Mapping[tuple[int, int], int] = field(default_factory=dict)

    @property
    def persons(self) -> tuple[int, ...]:
        return tuple(sorted(self.photos))


def events_presence(
    rows: Iterable[PresenceRow], *, min_photos: int, excluded: frozenset[int]
) -> list[EventPresence]:
    """The presence of every event in ``rows`` (in event order), without the ``excluded`` persons and with only the
    persons in at least ``min_photos`` shown photos of the event."""
    by_event: dict[int, list[PresenceRow]] = {}
    for row in rows:
        by_event.setdefault(row.event_key, []).append(row)
    out: list[EventPresence] = []
    for event_key, group in by_event.items():
        first = group[0]
        photo_persons = [
            tuple(p for p in row.persons if p not in excluded)
            for row in group
            if row.photo_key is not None
        ]
        counts: dict[int, int] = {}
        for persons in photo_persons:
            for person in persons:
                counts[person] = counts.get(person, 0) + 1
        present = {p: n for p, n in counts.items() if n >= min_photos}
        together: dict[tuple[int, int], int] = {}
        for persons in photo_persons:
            for pair in combinations(sorted(p for p in persons if p in present), 2):
                together[pair] = together.get(pair, 0) + 1
        out.append(
            EventPresence(
                event_key,
                first.start_local,
                first.end_local,
                first.n_shown or 0,
                present,
                together,
            )
        )
    return out


def present_relations(event: EventPresence) -> list[Relation]:
    """The ``present_at`` rows of one event: one per present person, supported by the event alone."""
    return [
        Relation(
            person,
            PRESENT_AT,
            event.event_key,
            n / event.n_shown,
            n_events=1,
            n_days=1,
            n_photos=n,
            first_at=event.start_local,
            last_at=event.end_local,
            support=(event.event_key,),
        )
        for person, n in sorted(event.photos.items())
    ]


@dataclass
class _Pair:
    weight: float = 0.0
    events: list[int] = field(default_factory=list)
    days: set[dt.date] = field(default_factory=set)
    photos: int = 0
    first: dt.datetime | None = None
    last: dt.datetime | None = None


class CoPresence:
    """The running totals of co-presence over the events added so far (the pairs stay in memory until the stage
    writes them: the decay depends on the day, so the weights are computed again every day)."""

    def __init__(
        self,
        *,
        today: dt.date,
        half_life_days: int,
        together_bonus: float,
        show_less: frozenset[int],
    ) -> None:
        self._today = today
        self._half_life = half_life_days
        self._bonus = together_bonus
        self._show_less = show_less
        self._pairs: dict[tuple[int, int], _Pair] = {}

    def _damp(self, person: int) -> float:
        return SHOW_LESS_WEIGHT if person in self._show_less else 1.0

    def add(self, event: EventPresence) -> None:
        """Count one event toward every pair of the persons present at it."""
        persons = event.persons
        if len(persons) < 2:
            return
        age = max(0, (self._today - event.end_local.date()).days)
        base = 2.0 ** (-age / self._half_life) / math.log2(1 + len(persons))
        for pair in combinations(persons, 2):
            bonus = 1 + self._bonus * (1 if event.together.get(pair, 0) > 0 else 0)
            total = self._pairs.setdefault(pair, _Pair())
            total.weight += base * bonus * self._damp(pair[0]) * self._damp(pair[1])
            total.events.append(event.event_key)
            total.days.add(event.start_local.date())
            total.photos += event.together.get(pair, 0)
            if total.first is None or event.start_local < total.first:
                total.first = event.start_local
            if total.last is None or event.end_local > total.last:
                total.last = event.end_local

    def relations(self) -> list[Relation]:
        """The ``with`` rows, both directions of every pair, in key order."""
        rows = [
            Relation(
                src,
                WITH,
                dst,
                total.weight,
                n_events=len(total.events),
                n_days=len(total.days),
                n_photos=total.photos,
                first_at=total.first,
                last_at=total.last,
                support=tuple(sorted(total.events)),
            )
            for (a, b), total in self._pairs.items()
            for src, dst in ((a, b), (b, a))
        ]
        return sorted(rows, key=lambda r: (r.src_key, r.dst_key))


def is_important(*, named: bool, n_days: int, min_days: int) -> bool:
    """The one importance rule: a named person, or one present on at least ``min_days`` distinct local days."""
    return named or n_days >= min_days
