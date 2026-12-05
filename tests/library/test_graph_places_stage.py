"""The stage ``places`` without a database: what it reads, what it hands the one relation writer and the entity
repository, when it starts the events job again, and what ``drop`` leaves (``knowledge_graph_plan.md`` 7.1, 7.2, 11).
Every position is synthetic."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain import graph_places as gp
from src.domain.graph_model import HomeModel, Relation, Residence, StageResult
from src.domain.graph_places import Cell, EventPlaces, PlaceCount, PlaceFact, PlaceIds, StoredPlace
from src.schemas.curation.memories_profile import GraphProfile
from src.services.library.graph import home_cut, places, stages


PROJECT = uuid.UUID(int=21)
TODAY = dt.date(2026, 12, 4)
HOUSE = (10.0, 20.0)
TOWN = PlaceIds('XX', '01', 111)
START = dt.datetime.fromisoformat('2020-03-01T10:00')


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _day(n: int) -> dt.date:
    return dt.date(2020, 1, 1) + dt.timedelta(days=n)


def _house_cells() -> list[Cell]:
    return [Cell(_day(d), HOUSE[0], HOUSE[1], 2, 1, TOWN) for d in (0, 10, 20, 35)]


def _event(key: int, *, located: int = 2, centre: gp.Point | None = HOUSE) -> EventPlaces:
    counts = (PlaceCount(TOWN, located),) if located else ()
    return EventPlaces(key, START, START + dt.timedelta(hours=1), centre, located, counts)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    seen = SimpleNamespace(
        policy='store',
        home_place=None,
        cells=_house_cells(),
        stored_frequent=[],
        cut=None,
        known_places={},
        chunks={},
        near={},
        diffs=[],
        stored_rows={},
        details=[],
        created=[],
        removed=[],
        forgotten=[],
        pinned=frozenset(),
        jobs=[],
        job_started=True,
        next_key=1000,
        reads=[],
    )

    async def policy(*, fresh: bool = False) -> tuple[str, int]:
        return seen.policy, 1

    async def read_values(*_a: Any) -> Any:
        return SimpleNamespace(home_place=seen.home_place, time_zone='Zone/Home')

    async def located_cells(*_a: Any) -> list[Cell]:
        seen.reads.append('cells')
        return seen.cells

    async def event_chunk(_s: Any, _p: Any, after: int, limit: int) -> list[EventPlaces]:
        seen.reads.append(('events', after, limit))
        return seen.chunks.get(after, [])

    async def neighbours(_s: Any, _p: Any, events: list[Any], hours: int) -> dict[int, Any]:
        seen.reads.append(('near', [e[0] for e in events], hours))
        return seen.near

    async def frequent_places(*_a: Any) -> list[StoredPlace]:
        return seen.stored_frequent

    async def place_entities(*_a: Any) -> dict[str, int]:
        return dict(seen.known_places)

    async def create_places(
        _s: Any, _p: Any, kind: str, _a: int, names: list[tuple[str | None, int | None]]
    ) -> list[int]:
        keys = list(range(seen.next_key, seen.next_key + len(names)))
        seen.next_key += len(names)
        seen.created.append((kind, names, keys))
        return keys

    async def write_details(_s: Any, _p: Any, rows: list[dict[str, Any]]) -> int:
        seen.details.extend(rows)
        return len(rows)

    async def forget(_s: Any, _p: Any, keys: list[int]) -> None:
        seen.forgotten.extend(keys)

    async def touched(_s: Any, relation: str, keys: list[int]) -> list[tuple[int, int]]:
        return seen.stored_rows.get((relation, 'touched'), [])

    async def stored_chunk(
        _s: Any, _p: Any, relation: str, after: int, _limit: int
    ) -> list[tuple[int, int]]:
        return seen.stored_rows.get((relation, after), [])

    async def write_diff(
        _s: Any,
        _p: Any,
        relation: str,
        analyser_id: int,
        built_on: dt.date,
        wanted: list[Relation],
        stored: list[tuple[int, int]],
    ) -> StageResult:
        seen.diffs.append((relation, analyser_id, built_on, list(wanted), list(stored)))
        return StageResult(len(wanted), len(stored), 0)

    async def lock(_s: Any, keys: list[int]) -> list[int]:
        return keys

    async def pinned_among(_s: Any, keys: list[int]) -> frozenset[int]:
        return frozenset(k for k in keys if k in seen.pinned)

    async def delete_entities(_s: Any, _p: Any, keys: list[int]) -> None:
        seen.removed.extend(keys)

    async def town_centre(*_a: Any) -> gp.Point | None:
        return (9.0, 19.0)

    async def area_centre(*_a: Any) -> gp.Point | None:
        return (9.0, 19.0)

    async def names(*_a: Any) -> dict[Any, str]:
        return {}

    async def cut_fingerprint(*_a: Any) -> str:
        return home_cut.NO_HOME if seen.cut is None else seen.cut

    async def start(project: uuid.UUID, kind: str, key: str, *, params: dict[str, str]) -> bool:
        seen.jobs.append((project, kind, key, params))
        return seen.job_started

    monkeypatch.setattr(places, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(places, 'project_tx', lambda session, _p: session)
    monkeypatch.setattr(places, 'read_location_policy', policy)
    monkeypatch.setattr(places.library_settings, 'read_values', read_values)
    monkeypatch.setattr(places.graph_reads, 'located_cells', located_cells)
    monkeypatch.setattr(places.graph_reads, 'event_places_chunk', event_chunk)
    monkeypatch.setattr(places.graph_reads, 'neighbours_in_time', neighbours)
    monkeypatch.setattr(places.graph_entities, 'frequent_places', frequent_places)
    monkeypatch.setattr(places.graph_entities, 'place_entities', place_entities)
    monkeypatch.setattr(places.graph_entities, 'create_places', create_places)
    monkeypatch.setattr(places.graph_entities, 'write_place_details', write_details)
    monkeypatch.setattr(places.graph_entities, 'forget_positions', forget)
    monkeypatch.setattr(places.graph_relations, 'touched_by_events', touched)
    monkeypatch.setattr(places.graph_relations, 'stored_chunk', stored_chunk)
    monkeypatch.setattr(places.graph_relations, 'write_diff', write_diff)
    monkeypatch.setattr(places, 'lock_entities', lock)
    monkeypatch.setattr(places.library_events, 'pinned_among', pinned_among)
    monkeypatch.setattr(places.library_events, 'delete_entities', delete_entities)
    monkeypatch.setattr(places.library_events, 'town_centre', town_centre)
    monkeypatch.setattr(places.library_events, 'area_centre', area_centre)
    monkeypatch.setattr(places.library_events, 'locality_names', names)
    monkeypatch.setattr(places.library_place_reads, 'admin1_names', names)
    monkeypatch.setattr(places, 'start_job_or_busy', start)
    monkeypatch.setattr(places.home_cut, 'cut_fingerprint', cut_fingerprint)
    return seen


def _ctx(cancelled: Any = lambda: False) -> stages.StageContext:
    return stages.StageContext(PROJECT, 77, GraphProfile(), TODAY, frozenset(), cancelled)


def _diff(world: SimpleNamespace, relation: str) -> list[Any]:
    return [d for d in world.diffs if d[0] == relation]


def test_the_stage_is_registered_with_a_version() -> None:
    assert 'places' in [n for n, _ in stages.STAGES]
    assert stages.version_of('places') == places.PLACES_VERSION


def test_dbscan_puts_close_cells_together_and_far_ones_apart() -> None:
    near = (HOUSE[0] + 0.002, HOUSE[1])  # about 220 m
    far = (HOUSE[0] + 0.05, HOUSE[1])  # about 5.5 km
    labels = places._labels([HOUSE, near, far])
    assert labels[HOUSE] == labels[near]
    assert labels[far] != labels[HOUSE]
    assert places._labels([]) == {}


@pytest.mark.asyncio
async def test_a_located_event_gets_an_at_row_to_its_place_and_to_the_home_it_is_in(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [_event(1), _event(2, located=0, centre=None)]}
    result = await places.places(_ctx())
    (_rel, analyser_id, built_on, wanted, stored) = _diff(world, 'at')[0]
    assert (analyser_id, built_on) == (77, TODAY)
    assert ('near', [2], 36) in world.reads, 'only the event with no located photo is estimated'
    kinds = {kind: keys for kind, _n, keys in world.created}
    home_key = kinds['frequent_place'][0]
    town_key = next(
        key
        for kind, names, keys in world.created
        for (_n, gid), key in zip(names, keys, strict=True)
        if kind == 'place' and gid == 111
    )
    assert sorted((r.src_key, r.dst_key, r.basis) for r in wanted) == [
        (1, home_key, 'located'),
        (1, town_key, 'located'),
    ]
    assert all(r.support == (1,) and r.relation == 'at' for r in wanted)
    assert stored == []
    assert result.written > 0


@pytest.mark.asyncio
async def test_the_place_entities_are_named_by_kind_and_carry_the_geonames_id(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [_event(1)]}
    await places.places(_ctx())
    made = {kind: names for kind, names, _k in world.created}
    assert made['frequent_place'] == [('Home', None)]
    assert sorted(g for _n, g in made['place'] if g) == [111]
    details = {d['place_key']: d for d in world.details if d.get('place_key')}
    assert details['locality:111']['place_kind'] == 'locality'
    assert details['locality:111']['visit_days'] == 1
    assert details['country:XX']['source'] == 'gazetteer'
    home = next(d for d in world.details if d.get('place_kind') == 'home')
    assert (home['source'], home['visit_days']) == ('inferred', 4)
    assert (home['active_from'], home['active_to']) == (None, None)


@pytest.mark.asyncio
async def test_the_within_rows_of_the_hierarchy_and_of_the_home_are_diffed_against_every_stored_one(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [_event(1)]}
    world.stored_rows = {('within', 0): [(5, 6)]}
    await places.places(_ctx())
    (_rel, _a, _b, wanted, stored) = _diff(world, 'within')[0]
    assert stored == [(5, 6)]
    by_name = {
        name[0] if name else None: key
        for kind, names, keys in world.created
        for name, key in zip(names, keys, strict=True)
        if kind == 'frequent_place'
    }
    home = by_name['Home']
    towns = {
        key: gid
        for kind, names, keys in world.created
        for (_n, gid), key in zip(names, keys, strict=True)
        if kind == 'place'
    }
    town = next(k for k, gid in towns.items() if gid == 111)
    pairs = {(r.src_key, r.dst_key) for r in wanted}
    assert (home, town) in pairs, 'the home is within its town'
    assert len(pairs) == 3, 'town in region, region in country, home in town'
    assert all(r.weight == 1.0 and r.relation == 'within' for r in wanted)


@pytest.mark.asyncio
async def test_a_new_home_starts_the_events_job_once_for_a_full_cut(world: SimpleNamespace) -> None:
    world.chunks = {0: [_event(1)]}
    await places.places(_ctx())
    [(project, kind, key, params)] = world.jobs
    assert (project, kind, params) == (PROJECT, 'library_events_build', {'scope': 'full'})
    assert key.startswith(f'library_events:graph_home:{PROJECT}:')


@pytest.mark.asyncio
async def test_a_home_the_events_were_cut_with_does_not_start_the_events_job(
    world: SimpleNamespace,
) -> None:
    world.cut = HomeModel((Residence(HOUSE, None, None),), None, None).fingerprint()
    home = PlaceFact(
        gp.HOME,
        (10.0, 20.0),
        0.0,
        _day(0),
        _day(35),
        4,
        _day(0) - dt.timedelta(60),
        _day(35) + dt.timedelta(60),
        gp.INFERRED,
        'locality:111',
        'XX',
    )
    world.stored_frequent = [StoredPlace(500, home)]
    world.chunks = {0: [_event(1)]}
    await places.places(_ctx())
    assert world.jobs == []
    assert world.created
    assert all(kind != 'frequent_place' or not names for kind, names, _k in world.created), (
        'the stored home is carried over, not made again'
    )


@pytest.mark.asyncio
async def test_a_moved_home_starts_the_job_and_the_old_entity_is_removed(
    world: SimpleNamespace,
) -> None:
    old = PlaceFact(
        gp.HOME, (30.0, 40.0), 0.0, _day(0), _day(35), 4, None, None, gp.INFERRED, None, None
    )
    world.stored_frequent = [StoredPlace(500, old)]
    await places.places(_ctx())
    assert len(world.jobs) == 1
    assert 500 in world.removed


@pytest.mark.asyncio
async def test_a_stale_place_a_claim_keeps_alive_becomes_a_plain_frequent_place(
    world: SimpleNamespace,
) -> None:
    old = PlaceFact(
        gp.HOME, (30.0, 40.0), 5.0, _day(0), _day(35), 4, _day(0), _day(90), gp.INFERRED, None, None
    )
    world.stored_frequent = [StoredPlace(500, old)]
    world.pinned = frozenset({500})
    await places.places(_ctx())
    assert 500 not in world.removed
    demoted = next(d for d in world.details if d['entity_key'] == 500)
    assert (demoted['place_kind'], demoted['active_from'], demoted['active_to']) == (
        'frequent',
        None,
        None,
    )


@pytest.mark.asyncio
async def test_a_deferred_start_is_logged_and_does_not_fail_the_stage(
    world: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    world.job_started = False
    with caplog.at_level('WARNING'):
        await places.places(_ctx())
    assert 'graph_home_recut_deferred' in caplog.text


@pytest.mark.asyncio
async def test_the_setting_with_no_photo_there_is_the_home(world: SimpleNamespace) -> None:
    world.home_place = 'locality:555'
    world.cells = []
    await places.places(_ctx())
    home = next(d for d in world.details if d.get('place_kind') == 'home')
    assert (home['source'], home['active_from'], home['centre_lat']) == ('setting', None, 9.0)


@pytest.mark.asyncio
async def test_store_coarse_rounds_every_stored_centre(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.policy = 'store_coarse'
    world.cells = [Cell(_day(d), 10.123, 20.456, 2, 1, TOWN) for d in (0, 10, 20, 35)]
    world.chunks = {
        0: [EventPlaces(1, START, START, (10.123456, 20.456789), 1, (PlaceCount(TOWN, 1),))]
    }
    await places.places(_ctx())
    for d in world.details:
        if d.get('centre_lat') is not None:
            assert d['centre_lat'] == round(d['centre_lat'], 2)
            assert d['centre_lon'] == round(d['centre_lon'], 2)


@pytest.mark.asyncio
async def test_drop_reads_no_position_and_removes_what_the_stage_wrote(
    world: SimpleNamespace,
) -> None:
    world.policy = 'drop'
    world.known_places = {'locality:111': 11}
    world.stored_frequent = [
        StoredPlace(500, PlaceFact(gp.HOME, HOUSE, 0.0, None, None, 0, None, None, gp.INFERRED))
    ]
    world.stored_rows = {('at', 0): [(1, 11)], ('within', 0): [(11, 12)]}
    world.pinned = frozenset({500})
    result = await places.places(_ctx())
    assert world.reads == [], 'no photo, cell or event is read under drop'
    assert [(d[0], d[3]) for d in world.diffs] == [('at', []), ('within', [])]
    assert [d[4] for d in world.diffs] == [[(1, 11)], [(11, 12)]]
    assert world.removed == [11]
    assert world.forgotten == [500], 'a place a claim keeps loses its position'
    assert world.jobs == []
    assert result.deleted == 4


@pytest.mark.asyncio
async def test_a_cancelled_job_stops_before_the_events_and_writes_no_home_change(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [_event(1)]}
    result = await places.places(_ctx(cancelled=lambda: True))
    assert _diff(world, 'at') == []
    assert world.jobs == []
    assert result.written >= 0


@pytest.mark.asyncio
async def test_a_deferred_recut_is_asked_for_again_by_the_next_build(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [_event(1)]}
    world.job_started = False
    await places.places(_ctx())
    assert len(world.jobs) == 1, 'the events job was busy: the cut was not recorded'
    world.job_started = True
    await places.places(_ctx())
    assert len(world.jobs) == 2, 'the next build compares with the record and asks again'


@pytest.mark.asyncio
async def test_a_library_with_no_home_that_was_never_cut_starts_nothing(
    world: SimpleNamespace,
) -> None:
    world.cells = []
    await places.places(_ctx())
    assert world.jobs == []


@pytest.mark.asyncio
async def test_the_start_key_carries_the_day_so_a_failed_cut_is_tried_again_tomorrow(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [_event(1)]}
    await places.places(_ctx())
    tomorrow = stages.StageContext(
        PROJECT, 77, GraphProfile(), TODAY + dt.timedelta(days=1), frozenset(), lambda: False
    )
    await places.places(tomorrow)
    keys = [j[2] for j in world.jobs]
    assert len(set(keys)) == 2
    assert keys[0].endswith(TODAY.isoformat())
