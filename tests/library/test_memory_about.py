"""What a memory is about, from a pool and a candidate (stand-in reads, no database): the person, group, entities,
holiday and located places, each once with the share it holds in the pool (``knowledge_graph_plan.md`` 8.3)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import graph_entities
from src.domain.memory_selection import Shot
from src.services.library.event_graph_facts import GraphFacts
from src.services.library.memories import about, shots
from src.services.library.memories.candidate_types import Candidate
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest

DAY = dt.date(2024, 5, 10)
ANA, BO, GROUP, TRIP, EVENT, HOLIDAY, PLACE, HOME = 11, 12, 70, 80, 81, 90, 91, 92


def _shot(key: int, *people: int) -> Shot:
    return Shot(
        key, dt.datetime(2024, 5, 10, 12, tzinfo=dt.UTC), 0.8, 1.0, people=frozenset(people)
    )


def _pool(*sets: tuple[int, ...]) -> shots.Pool:
    return shots.Pool(tuple(_shot(i, *p) for i, p in enumerate(sets, start=1)), {})


def _candidate(kind: str, **more: Any) -> Candidate:
    return Candidate(kind, f'{kind}:1', DAY, DAY, 4, **more)


def _subjects(monkeypatch: pytest.MonkeyPatch, c: Candidate, pool: shots.Pool) -> dict[int, float]:
    async def holidays(*_a: Any) -> dict[str, int]:
        return {'holiday:PT:christmas': HOLIDAY}

    monkeypatch.setattr(graph_entities, 'holiday_entities', holidays)
    found = asyncio.run(about.subjects_of(fake_session(SimpleNamespace()), uuid.uuid4(), c, pool))
    return {s.entity_key: s.weight for s in found}


def test_a_person_memory_is_about_the_person_by_their_share_of_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _pool((ANA,), (ANA, BO), (BO,), (ANA,))
    assert _subjects(monkeypatch, _candidate('person', person_key=ANA), pool) == {ANA: 0.75}


def test_a_group_memory_is_about_the_group_by_the_photos_that_show_two_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _pool((ANA, BO), (ANA, BO), (ANA,), (BO,))
    c = _candidate('group', group_key=GROUP, members=(ANA, BO))
    assert _subjects(monkeypatch, c, pool) == {GROUP: 0.5}


def test_an_event_memory_is_about_its_events_and_the_places_a_photo_put_it_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = GraphFacts(places=((PLACE, 0.8, 'located'), (HOME, 1.0, 'estimated')))
    c = _candidate('event', entity_key=EVENT, joined=(EVENT + 100,), graph=graph)
    found = _subjects(monkeypatch, c, _pool((ANA,)))
    assert found == {EVENT: 1.0, EVENT + 100: 1.0, PLACE: 0.8}, 'an estimated place is never named'


def test_a_trip_is_about_the_trip_and_a_holiday_about_the_holiday(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _subjects(monkeypatch, _candidate('trip', entity_key=TRIP), _pool((ANA,))) == {TRIP: 1.0}
    c = _candidate('holiday', holiday_key='holiday:PT:christmas')
    assert _subjects(monkeypatch, c, _pool((ANA,))) == {HOLIDAY: 1.0}
    unknown = _candidate('holiday', holiday_key='holiday:PT:unknown')
    assert _subjects(monkeypatch, unknown, _pool((ANA,))) == {}


def test_a_last_seen_memory_is_about_the_person_and_the_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _candidate('last_seen', person_key=ANA, about_event=EVENT)
    assert _subjects(monkeypatch, c, _pool((ANA,), (ANA,))) == {ANA: 1.0, EVENT: 1.0}


def test_a_birthday_is_about_its_person(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _candidate('birthday', about_persons=(ANA,))
    assert _subjects(monkeypatch, c, _pool((ANA,), (BO,))) == {ANA: 0.5}


def test_a_subject_with_no_share_is_not_a_subject(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _subjects(monkeypatch, _candidate('person', person_key=ANA), _pool((BO,))) == {}
    assert _subjects(monkeypatch, _candidate('person', person_key=ANA), shots.Pool((), {})) == {}
