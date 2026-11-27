"""The facts of a month or year memory, against a database (pending the wave run).

The eight-photo world of June 2019 is grown to ten eligible photos so every number can be written by hand:
two more photos on 3 June (three that day), people on them, towns on most, and three trips. A rule, a hidden
photo, an unnamed person and the location policy ``drop`` each change the answer as the owner's rules say.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from _exclusion_worlds import _analyser, _face, _person, _sql, add_june_photo, create_person_rule
from _memories_world import JUNE, bound, build, meanings_off, small_profile
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.session import async_session_factory
from src.schemas.curation.library_create import MemoriesQuery
from src.services.library.memories import detail
from src.services.library.memories.candidates import Candidate


pytestmark = [pytest.mark.db, pytest.mark.asyncio]

LISBON, PORTO, FARO, EVORA = 2267057, 2735943, 2268337, 2268339


@pytest.fixture(autouse=True)
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


def _at(year: int, month: int, day: int) -> dt.datetime:
    return dt.datetime.combine(dt.date(year, month, day), dt.time.min)


def _produce(kind: str):
    async def produce(_session: Any, _ctx: Any) -> list[Candidate]:
        first, last = dt.date(2019, 6, 1), dt.date(2019, 6, 30)
        return [
            Candidate(
                kind,
                f'{kind}:1',
                first,
                last,
                10,
                {'month': 6, 'year': 2019, 'unit': 'month'},
                ranges=tuple(JUNE),
            )
        ]

    return produce


def _place(world: dict[str, Any], photo: int, geonames: int, name: str) -> None:
    _sql(
        world['pg'],
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, country_code, '
        'admin1, locality) VALUES (%s, %s, %s, %s, %s, %s, %s)',
        photo, world['project'], _analyser(world['pg'], 'geocoder'), geonames, 'PT', '14', name,
    )  # fmt: skip


def _trip(world: dict[str, Any], name: str, first: dt.datetime, last: dt.datetime) -> None:
    pg, project = world['pg'], world['project']
    ((key,),) = _sql(
        pg,
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'trip', %s) "
        'RETURNING entity_key',
        project, _analyser(pg, 'events'),
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'trip', %s, 'active', 1, now())",
        key, project, name,
    )  # fmt: skip
    _sql(
        pg,
        'INSERT INTO event_details (entity_key, project_id, start_local, end_local, photo_count, '
        'away_from_home, segmenter_version, analyser_id) VALUES (%s, %s, %s, %s, 5, true, %s, %s)',
        key, project, first, last, 'facts', _analyser(pg, 'events'),
    )  # fmt: skip


async def _grown(world: dict[str, Any]) -> dict[str, Any]:
    """Ten eligible photos: day 1 to 8 one each, two more on 3 June. Returns the extra photos."""
    pg, project = world['pg'], world['project']
    keys = world['keys']
    first = await add_june_photo(world, 3)
    second = await add_june_photo(world, 3)
    detector, grouping = _analyser(pg, 'face_detector'), _analyser(pg, 'face_grouping')
    cy, _ = _person(pg, project, grouping, 'Cy')
    di, _ = _person(pg, project, grouping, 'Di')
    ghost, _ = _person(pg, project, grouping, 'Ghost')
    _sql(pg, 'UPDATE entity_state SET name = NULL WHERE entity_key = %s', ghost)
    ana = _sql(pg, "SELECT entity_key FROM entity_state WHERE name = 'Ana' AND project_id = %s", project)[0][0]  # fmt: skip
    bo = _sql(pg, "SELECT entity_key FROM entity_state WHERE name = 'Bo' AND project_id = %s", project)[0][0]  # fmt: skip
    _face(pg, project, first, detector, ana, 'assigned')
    _face(pg, project, first, detector, bo, 'confirmed')
    _face(pg, project, second, detector, bo, 'confirmed')
    _face(pg, project, keys[4], detector, cy, 'assigned')
    _face(pg, project, keys[5], detector, di, 'assigned')
    for photo in (keys[3], keys[6], keys[7]):
        _face(pg, project, photo, detector, ghost, 'assigned')
    _sql(
        pg,
        "UPDATE analysis_ledger SET state = 'done' WHERE project_id = %s AND photo_key = ANY(%s)",
        project, [first, second],
    )  # fmt: skip
    for photo in (*keys[:4], first):
        _place(world, photo, LISBON, 'Lisbon')
    for photo in keys[4:6]:
        _place(world, photo, PORTO, 'Porto')
    _place(world, keys[6], FARO, 'Faro')
    _place(world, keys[7], EVORA, 'Evora')
    day = dt.timedelta(days=1)
    start = _at(2019, 6, 10)
    _trip(world, 'Weekend away', start, start + 2 * day)
    _trip(world, 'Algarve', _at(2019, 6, 15), _at(2019, 6, 20))
    _trip(world, 'Too late', _at(2019, 6, 29), _at(2019, 7, 3))
    return {'first': first, 'second': second}


async def _memory(world: dict[str, Any], kind: str = 'period') -> Any:
    await build(world, kind, _produce(kind))
    async with async_session_factory()() as session:
        listed = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
    async with async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], listed.memories[0].memory_id)


def _by_key(memory: Any) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for f in memory.facts:
        out.setdefault(f.key, []).append(f)
    return out


async def test_a_period_memory_says_its_numbers(world: dict[str, Any]) -> None:
    await _grown(world)
    async with bound(world):
        facts = _by_key(await _memory(world))
    assert [f.value for f in facts['facts.photos']] == [10]
    assert facts['facts.photos'][0].label == 'Photos chosen for memories'
    assert [f.value for f in facts['facts.days']] == [8]
    assert [(f.value, f.count) for f in facts['facts.busiest_day']] == [('2019-06-03', 3)]
    assert [(f.value, f.count, f.ref_kind) for f in facts['facts.people']] == [
        ('Bo', 3, 'person'), ('Ana', 2, 'person'), ('Cy', 1, 'person'),
    ]  # fmt: skip
    assert [f.ref_id for f in facts['facts.people'][:2]] == [world['bo'], world['ana']]
    assert [(f.value, f.count, f.ref_id) for f in facts['facts.places']] == [
        ('Lisbon', 5, f'locality:{LISBON}'),
        ('Porto', 2, f'locality:{PORTO}'),
        ('Faro', 1, f'locality:{FARO}'),
    ]
    assert [f.value for f in facts['facts.trips']] == [2]  # the one that ends in July is out
    assert [f.value for f in facts['facts.longest_trip']] == ['Algarve']


async def test_a_person_blocked_by_a_rule_and_their_photos_are_in_no_fact(
    world: dict[str, Any],
) -> None:
    extra = await _grown(world)
    await create_person_rule(world, 'block')  # Ana: keys[0], keys[1] and the first extra photo
    async with bound(world):
        facts = _by_key(await _memory(world))
    assert [f.value for f in facts['facts.photos']] == [7]
    assert [f.value for f in facts['facts.people']] == ['Bo', 'Cy', 'Di']
    assert [f.count for f in facts['facts.people']] == [2, 1, 1]
    assert [(f.value, f.count) for f in facts['facts.busiest_day']] == [('2019-06-03', 2)]
    assert extra['first'] in world['ids']


async def test_a_hidden_photo_is_not_counted(world: dict[str, Any]) -> None:
    await _grown(world)
    _sql(
        world['pg'], 'UPDATE photo_state SET archived = true WHERE photo_key = %s', world['keys'][7]
    )
    async with bound(world):
        facts = _by_key(await _memory(world))
    assert [f.value for f in facts['facts.photos']] == [9]
    assert [f.value for f in facts['facts.days']] == [7]


async def test_an_unnamed_person_is_never_listed(world: dict[str, Any]) -> None:
    await _grown(world)  # the unnamed person holds three photos, as many as the first of the list
    async with bound(world):
        facts = _by_key(await _memory(world))
    assert len(facts['facts.people']) == 3
    assert 'Ghost' not in [f.value for f in facts['facts.people']]


async def test_with_the_location_policy_drop_there_is_no_place_fact(world: dict[str, Any]) -> None:
    await _grown(world)
    _sql(
        world['pg'],
        'INSERT INTO project_settings (project_id, location_policy, updated_by) '
        "VALUES (%s, 'drop', 'test') ON CONFLICT (project_id) DO UPDATE SET location_policy = 'drop'",
        world['project'],
    )
    async with bound(world):
        facts = _by_key(await _memory(world))
    assert 'facts.places' not in facts
    assert 'facts.people' in facts


async def test_a_memory_of_another_kind_has_no_facts(world: dict[str, Any]) -> None:
    await _grown(world)
    async with bound(world):
        assert (await _memory(world, 'trip')).facts == []


async def test_the_answer_issues_four_statements_for_the_facts_and_none_per_row(
    world: dict[str, Any],
) -> None:
    await _grown(world)
    seen: list[str] = []

    def capture(_c: Any, _cur: Any, statement: str, _p: Any, _ctx: Any, _m: Any) -> None:
        seen.append(statement)

    async with bound(world):
        await build(world, 'period', _produce('period'))
        async with async_session_factory()() as session:
            listed = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
        event.listen(Engine, 'before_cursor_execute', capture)
        try:
            async with async_session_factory()() as session:
                await detail.get_memory(session, world['project'], listed.memories[0].memory_id)
        finally:
            event.remove(Engine, 'before_cursor_execute', capture)
    grouped = [
        s for s in seen if 'GROUP BY' in s and ('photo_state s' in s or 'event_details' in s)
    ]
    trips = [s for s in seen if 'FROM event_details d' in s]
    # F1 days, F2 people, F3 places (three photo_state aggregates) and F4 trips
    assert len([s for s in grouped if 'date_trunc' in s]) == 1
    assert len([s for s in grouped if 'count(DISTINCT p.photo_key)' in s]) == 1
    assert len([s for s in grouped if 'photo_places' in s]) == 1
    assert len(trips) == 1
