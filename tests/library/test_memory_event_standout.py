"""The event producer makes no memory of an ordinary day and one of an outing, from stand-in reads. The rule
itself is in ``tests/domain/test_event_standout.py``; the statements are planned in
``tests/db/test_memory_plans.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import library_memory_person_reads as person_reads, library_memory_reads as reads
from src.domain.place_names import PlaceNames
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library import event_standout
from src.services.library.event_graph_facts import GraphFacts
from src.services.library.memories import candidates, shots
from src.services.library.memories.candidate_types import BuildContext, Candidate
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

DAY0 = dt.datetime(2026, 5, 1, 10, 0, tzinfo=dt.UTC)
PROFILE = MemoriesProfileBody.model_validate(
    {'minimums': {'event_photos': 1, 'event_median_factor': 0, 'event': 1}}
)


def _row(key: int, day: int, *, away: bool = False, photos: int = 20) -> reads.EventRow:
    start = DAY0 + dt.timedelta(days=day)
    return reads.EventRow(
        key, 'event', start, start + dt.timedelta(hours=2), photos, None, away, None
    )


def _candidates(
    monkeypatch: pytest.MonkeyPatch,
    rows: list[reads.EventRow],
    profile: MemoriesProfileBody = PROFILE,
    graph: dict[int, GraphFacts] | None = None,
    utility: dict[int, int] | None = None,
) -> list[Candidate]:
    async def event_rows(
        _s: Any, _p: Any, kind: str, after: Any, _limit: int
    ) -> list[reads.EventRow]:
        return [] if kind == 'trip' or after is not None else rows

    async def median(*_a: Any) -> float:
        return 0.0

    async def named(*_a: Any) -> dict[int, person_reads.EventPeople]:
        return {}

    async def counts(_s: Any, _p: Any, keys: Any, *_a: Any) -> dict[int, int]:
        return dict.fromkeys(keys, 20)

    async def the_graph(*_a: Any) -> dict[int, Any]:
        return graph or {}

    async def utility_of(_s: Any, _p: Any, keys: Any) -> dict[int, int]:
        return {k: n for k, n in (utility or {}).items() if k in keys}

    monkeypatch.setattr(event_standout, 'graph_of', the_graph)
    monkeypatch.setattr(reads, 'event_rows', event_rows)
    monkeypatch.setattr(reads, 'median_event_size', median)
    monkeypatch.setattr(reads, 'eligible_counts', counts)
    monkeypatch.setattr(person_reads, 'people_of_events', named)
    monkeypatch.setattr(reads, 'utility_counts', utility_of)
    ctx = BuildContext(
        uuid.uuid4(),
        profile,
        dt.date(2026, 7, 1),
        Eligibility(('s.x',), {}),
        names=PlaceNames(places=True, towns=True, event_labels=True),
    )
    return asyncio.run(candidates.events(fake_session(SimpleNamespace()), ctx))


def _run(
    monkeypatch: pytest.MonkeyPatch,
    rows: list[reads.EventRow],
    profile: MemoriesProfileBody = PROFILE,
) -> list[str]:
    return [c.subject for c in _candidates(monkeypatch, rows, profile)]


def test_a_library_of_routine_days_makes_no_event_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run(monkeypatch, [_row(100 + d, d) for d in range(30)]) == []


def test_an_outing_among_routine_days_makes_one_event_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(100 + d, d) for d in range(30)] + [_row(1, 40, away=True)]
    assert _run(monkeypatch, rows) == ['event:1']


def test_notable_days_in_a_row_are_one_event_memory_named_by_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(100 + d, d) for d in range(30)]
    rows += [_row(1, 40, photos=400), _row(2, 41, photos=80), _row(3, 42, photos=400)]
    assert _run(monkeypatch, rows) == ['event:1']


def test_the_pool_of_a_joined_memory_reads_every_event_of_the_stay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def members(_s: Any, _p: Any, keys: Any, *_a: Any) -> list[tuple[int, int]]:
        asked.extend(keys)
        return [(1, 7), (2, 5), (3, 6)]

    monkeypatch.setattr(shots.reads, 'eligible_members', members)
    c = Candidate('event', 'event:1', DAY0.date(), DAY0.date(), 3, entity_key=1, joined=(2, 3))
    found = asyncio.run(
        shots.pool_keys(fake_session(SimpleNamespace()), uuid.uuid4(), c, Eligibility(('s.x',), {}))
    )
    assert asked == [1, 2, 3]
    assert found == [5, 6, 7]


def test_a_month_keeps_only_its_most_notable_event_memories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(100 + d, d) for d in range(30)]
    rows += [_row(1, 40, photos=300), _row(2, 45, photos=900, away=True), _row(3, 50, photos=600)]
    capped = MemoriesProfileBody.model_validate(
        {**PROFILE.model_dump(), 'surfacing': {'max_events_per_month': 2}}
    )
    assert 'event:2' in _run(monkeypatch, rows, capped)  # away from home: the best score
    assert len(_run(monkeypatch, rows, capped)) == 2
    assert sorted(_run(monkeypatch, rows)) == ['event:1', 'event:2', 'event:3']


def test_an_event_memory_carries_what_the_graph_says_of_its_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(100 + d, d) for d in range(30)] + [
        _row(1, 40, photos=400),
        _row(2, 41, photos=400),
    ]
    graph = {
        1: GraphFacts(first_place=1.0, first_name='France', first_basis='located'),
        2: GraphFacts(reunion=1.0),
    }
    (event,) = _candidates(monkeypatch, rows, graph=graph)
    assert (event.subject, event.joined) == ('event:1', (2,))
    assert event.graph is not None
    assert (event.graph.first_place, event.graph.reunion, event.graph.first_name) == (
        1.0,
        1.0,
        'France',
    )


def test_the_graph_alone_can_lift_a_quiet_day_into_a_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_row(100 + d, d) for d in range(30)] + [_row(1, 40, photos=20)]
    graph = {1: GraphFacts(first_place=1.0, reunion=1.0)}  # 0.5 + 0.5 against the bar of 0.8
    assert [c.subject for c in _candidates(monkeypatch, rows, graph=graph)] == ['event:1']


def _child(key: int, trip: int | None, day: int, *, away: bool, days: int = 1) -> reads.EventRow:
    start = DAY0 + dt.timedelta(days=day)
    return reads.EventRow(
        key, 'event', start, start + dt.timedelta(days=days - 1, hours=2), 9, None, away, trip
    )


def test_a_trip_is_away_on_the_days_of_its_away_events_only() -> None:
    rows = [
        _child(1, 50, 2, away=True),
        _child(2, 50, 3, away=True, days=2),
        _child(3, 50, 6, away=False),  # a day at home inside the trip
        _child(4, 51, 9, away=False),
        _child(5, None, 3, away=True),  # an away event of no trip
    ]
    days = candidates._away_days(rows)
    day = DAY0.date()
    assert days == {50: frozenset(day + dt.timedelta(days=d) for d in (2, 3, 4))}
    assert 51 not in days


def test_a_trip_with_no_away_event_is_no_candidate_and_one_with_some_spans_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def counts(_s: Any, _p: Any, keys: Any, *_a: Any) -> dict[int, int]:
        return dict.fromkeys(keys, 20)

    monkeypatch.setattr(candidates.reads, 'eligible_counts', counts)
    ctx = BuildContext(None, PROFILE, dt.date(2026, 7, 1), Eligibility((), {}))
    trips = [
        reads.EventRow(50, 'trip', DAY0, DAY0 + dt.timedelta(days=20), 99, None, True, None),
        reads.EventRow(51, 'trip', DAY0, DAY0 + dt.timedelta(days=20), 99, None, True, None),
    ]
    away = candidates._away_days([_child(1, 50, 5, away=True), _child(2, 50, 7, away=True)])
    found = asyncio.run(
        candidates._from_entities(
            fake_session(SimpleNamespace()),
            ctx,
            'trip',
            [[t] for t in trips],
            1,
            away=away,
        )
    )
    (only,) = found
    assert only.entity_key == 50
    assert (only.period_start, only.period_end) == (
        DAY0.date() + dt.timedelta(days=5),
        DAY0.date() + dt.timedelta(days=7),
    )
    assert only.facts['days'] == 2, 'the days away, not the span'
    assert only.away_days == frozenset(DAY0.date() + dt.timedelta(days=d) for d in (5, 7))


def test_a_day_at_home_of_screenshots_and_receipts_is_no_event_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The utility counts of the events reach the rule: a busy day at home whose photos are mostly screenshots,
    documents or receipts makes no memory, while a busy day of the same size with none does."""
    rows = [
        *(_row(100 + d, d) for d in range(30)),
        _row(1, 40, photos=400),
        _row(2, 42, photos=400),
    ]
    made = [c.subject for c in _candidates(monkeypatch, rows, utility={2: 300})]
    assert made == ['event:1']
