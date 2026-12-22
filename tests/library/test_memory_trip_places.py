"""A trip memory is titled with the place its events are at in the graph, not with the place label of the trip row
(``knowledge_graph_plan.md`` 7.4). The reads are stand-ins; the rule is ``tests/domain/test_graph_trips.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import graph_reads, library_memory_reads as reads
from src.domain.graph_trips import TripPlace
from src.domain.place_names import PlaceNames
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories import candidates
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

DAY0 = dt.datetime(2026, 5, 1, 10, 0, tzinfo=dt.UTC)
PROFILE = MemoriesProfileBody.model_validate({'minimums': {'trip': 1}})


def _trip(key: int, day: int, label: str | None) -> reads.EventRow:
    start = DAY0 + dt.timedelta(days=day)
    return reads.EventRow(key, 'trip', start, start + dt.timedelta(days=3), 40, label, True, None)


def _away_event(trip: reads.EventRow) -> reads.EventRow:
    """An event of the trip's first day, away from home: a trip holds only its days away, so a trip with no such
    event is no candidate (``ecd8af142``)."""
    return reads.EventRow(
        trip.entity_key + 100,
        'event',
        trip.start_local,
        trip.start_local,
        10,
        None,
        True,
        trip.entity_key,
    )


def _facts(
    monkeypatch: pytest.MonkeyPatch,
    rows: list[reads.EventRow],
    places: dict[int, list[TripPlace]],
    asked: list[Any] | None = None,
) -> dict[str, Any]:
    async def event_rows(
        _s: Any, _p: Any, kind: str, after: Any, _limit: int
    ) -> list[reads.EventRow]:
        if after is not None:
            return []
        return rows if kind == 'trip' else [_away_event(r) for r in rows]

    async def counts(_s: Any, _p: Any, keys: Any, *_a: Any) -> dict[int, int]:
        return dict.fromkeys(keys, 40)

    async def trip_places(_s: Any, _p: Any, keys: Any) -> dict[int, list[TripPlace]]:
        if asked is not None:
            asked.append(list(keys))
        return {k: v for k, v in places.items() if k in keys}

    monkeypatch.setattr(reads, 'event_rows', event_rows)
    monkeypatch.setattr(reads, 'eligible_counts', counts)
    monkeypatch.setattr(graph_reads, 'trip_places', trip_places)
    ctx = BuildContext(
        uuid.uuid4(),
        PROFILE,
        dt.date(2026, 7, 1),
        Eligibility(('s.x',), {}),
        names=PlaceNames(places=True, towns=True, event_labels=True),
    )
    found = asyncio.run(candidates.trips(fake_session(SimpleNamespace()), ctx))
    return {c.subject: dict(c.facts) for c in found}


def test_the_title_place_of_a_trip_comes_from_the_places_its_events_are_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_trip(1, 0, 'Somewhere else, Spain')]
    places = {1: [TripPlace('locality:1', 'Aveiro', 'admin1:PT.02', 3)]}
    assert _facts(monkeypatch, rows, places)['trip:1']['place'] == 'Aveiro, Portugal'


def test_a_trip_no_place_holds_enough_of_is_titled_by_its_dates_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_trip(1, 0, 'Row label, Portugal'), _trip(2, 10, None)]
    places = {
        1: [
            TripPlace('locality:1', 'A', 'admin1:PT.02', 1),
            TripPlace('locality:2', 'B', 'admin1:PT.02', 1),
            TripPlace('locality:3', 'C', 'admin1:PT.02', 1),
            TripPlace('locality:4', 'D', 'admin1:PT.02', 1),
        ]
    }
    found = _facts(monkeypatch, rows, places)
    assert 'place' not in found['trip:1'], 'the row label is not a place fact of the graph'
    assert 'place' not in found['trip:2']


def test_the_places_are_read_a_chunk_of_trips_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(candidates, 'TRIP_CHUNK', 2)
    asked: list[Any] = []
    rows = [_trip(k, k, None) for k in (1, 2, 3, 4, 5)]
    _facts(monkeypatch, rows, {}, asked)
    assert [len(a) for a in asked] == [2, 2, 1]
