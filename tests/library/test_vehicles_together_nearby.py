"""The plates seen with a vehicle and near it (plan 15 section 4.5, queries Q4 and Q5): the arrays the sightings give the
statements, the grouping, the radius re-check, the order and the keyset. Offline; the statements are proved by
``tests/db/test_vehicle_analyst_plans.py`` (pending the wave run)."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.db.repos import library_vehicle_reads as reads
from src.schemas.curation.library_vehicles import VehicleNearbyQuery, VehicleTogetherQuery
from src.services.library import sightings


PROJECT = uuid.UUID(int=9)
SESSION: Any = None
T0 = dt.datetime.fromisoformat('2024-03-02T08:00:00')


def _sighting(
    kind: str, ref: int, minutes: int, lat: float | None = 38.7, lon: float | None = -9.1
) -> dict[str, Any]:
    return {
        'kind': kind,
        'ref': ref,
        'photo_key': 100 + ref,
        'seen': T0 + dt.timedelta(minutes=minutes),
        'start_s': 2.0,
        'end_s': 8.0,
        'lat': lat,
        'lon': lon,
    }


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'latest': [],
        'together': [],
        'nearby': [],
        'calls': {},
        'policy': 'store',
    }

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def visible(_s: Any, _p: Any) -> Any:
        from src.db.queries.library_filter import LibraryScope
        from src.domain.library_filter import LibraryFilterSpec
        from src.services.library import query

        scope = LibraryScope(project_id=PROJECT, location_policy=state['policy'])
        return scope, query.build(scope, query.ListSpec(LibraryFilterSpec()))

    async def fetch(_s: Any, kind: str, _w: Any, _p: Any, **kw: Any) -> list[dict[str, Any]]:
        state['calls'].setdefault('sightings', []).append((kind, kw['limit'], kw['positioned']))
        return [r for r in state['latest'] if r['kind'] == kind]

    async def together(_s: Any, **kw: Any) -> list[dict[str, Any]]:
        state['calls']['together'] = kw
        return state['together']

    async def nearby(_s: Any, _w: Any, _p: Any, **kw: Any) -> list[dict[str, Any]]:
        state['calls']['nearby'] = kw
        return state['nearby']

    monkeypatch.setattr(sightings, 'project_tx', tx)
    monkeypatch.setattr(sightings.vehicles, 'visible', visible)
    monkeypatch.setattr(sightings.sightings_reads, 'sightings', fetch)
    monkeypatch.setattr(sightings.reads, 'together', together)
    monkeypatch.setattr(sightings.reads, 'nearby', nearby)
    return state


@pytest.mark.asyncio
async def test_together_reads_the_latest_five_hundred_sightings_as_arrays_and_groups_the_two_kinds(
    world: dict[str, Any],
) -> None:
    world['latest'] = [_sighting('p', 1, 0), _sighting('p', 2, 5), _sighting('v', 3, 9)]
    world['together'] = [
        {'vehicle': 'XY987', 'together': 2, 'last_together': T0, 'shown': 'XY-987'},
        {
            'vehicle': 'XY987',
            'together': 1,
            'last_together': T0 + dt.timedelta(hours=1),
            'shown': 'XY987',
        },
        {'vehicle': 'CD456', 'together': 3, 'last_together': T0, 'shown': 'CD-456'},
    ]
    got = await sightings.vehicle_together(
        SESSION, PROJECT, 'AB123', VehicleTogetherQuery(window_s=90)
    )
    assert [(v.vehicle_id, v.together_count) for v in got.vehicles] == [('CD456', 3), ('XY987', 3)]
    assert got.vehicles[1].last_together == '2024-03-02T09:00:00'
    call = world['calls']['together']
    assert call['window_s'] == 90.0
    assert call['vehicle'] == 'AB123'
    assert call['photo_rows']['photos'] == [102, 101]
    assert call['video_rows']['photos'] == [103]
    assert call['video_rows']['starts'] == [2.0]
    assert call['video_rows']['ends'] == [8.0]
    assert world['calls']['sightings'][0][1] == sightings.TOGETHER_SIGHTINGS


@pytest.mark.asyncio
async def test_together_pages_by_keyset_in_count_then_plate_order(world: dict[str, Any]) -> None:
    world['latest'] = [_sighting('p', 1, 0)]
    world['together'] = [
        {'vehicle': v, 'together': n, 'last_together': T0, 'shown': v}
        for v, n in (('AA1', 2), ('BB2', 2), ('CC3', 1))
    ]
    seen: list[str] = []
    cursor = None
    for _ in range(4):
        page = await sightings.vehicle_together(
            SESSION, PROJECT, 'AB123', VehicleTogetherQuery(limit=1, cursor=cursor)
        )
        seen += [v.vehicle_id for v in page.vehicles]
        cursor = page.next_cursor
        if cursor is None:
            break
    assert seen == ['AA1', 'BB2', 'CC3']


@pytest.mark.asyncio
async def test_nearby_keeps_the_plates_within_the_radius_and_counts_shared_places(
    world: dict[str, Any],
) -> None:
    world['latest'] = [
        _sighting('p', 1, 0, 38.7000, -9.1000),
        _sighting('v', 2, 9, 38.8000, -9.2000),
    ]
    world['nearby'] = [
        {'probe': 2, 'vehicle': 'XY987', 'shown': 'XY-987', 'lat': 38.70002, 'lon': -9.1},
        {'probe': 1, 'vehicle': 'XY987', 'shown': 'XY-987', 'lat': 38.80050, 'lon': -9.2},
        {'probe': 2, 'vehicle': 'FAR11', 'shown': 'FAR11', 'lat': 38.7009, 'lon': -9.1},
    ]
    got = await sightings.vehicle_nearby(
        SESSION, PROJECT, 'AB123', VehicleNearbyQuery(radius_m=100)
    )
    assert [(v.vehicle_id, v.shared_places) for v in got.vehicles] == [('XY987', 2)]
    assert got.vehicles[0].nearest_m <= 3
    boxes = world['calls']['nearby']['boxes']
    assert len(boxes) == 2
    assert all(len(b) == 4 for b in boxes)
    assert world['calls']['sightings'][0][1:] == (sightings.NEARBY_SIGHTINGS, True)


@pytest.mark.asyncio
async def test_a_larger_radius_keeps_the_farther_plate(world: dict[str, Any]) -> None:
    world['latest'] = [_sighting('p', 1, 0, 38.7000, -9.1000)]
    world['nearby'] = [
        {'probe': 1, 'vehicle': 'FAR11', 'shown': 'FAR11', 'lat': 38.7009, 'lon': -9.1}
    ]
    small = await sightings.vehicle_nearby(
        SESSION, PROJECT, 'AB123', VehicleNearbyQuery(radius_m=50)
    )
    large = await sightings.vehicle_nearby(
        SESSION, PROJECT, 'AB123', VehicleNearbyQuery(radius_m=150)
    )
    assert small.vehicles == []
    assert [v.vehicle_id for v in large.vehicles] == ['FAR11']


@pytest.mark.asyncio
async def test_nearby_reads_nothing_when_positions_are_not_served_or_the_vehicle_has_none(
    world: dict[str, Any],
) -> None:
    world['latest'] = [_sighting('p', 1, 0)]
    world['policy'] = 'drop'
    assert (
        await sightings.vehicle_nearby(SESSION, PROJECT, 'AB123', VehicleNearbyQuery())
    ).vehicles == []
    world['policy'] = 'store'
    world['latest'] = []
    assert (
        await sightings.vehicle_nearby(SESSION, PROJECT, 'AB123', VehicleNearbyQuery())
    ).vehicles == []
    assert 'nearby' not in world['calls']


def test_the_statements_read_the_identitys_arrays_and_bound_each_place() -> None:
    photos = reads.nearby_photos_sql(['s.project_id = :p'])
    videos = reads.nearby_videos_sql(['s.project_id = :p'])
    assert 'public.op_state_photos_in_box(m.b)' in photos
    assert 'public.op_tracks_in_box(m.b)' in videos
    assert photos.endswith('LIMIT :per) AS x')
    assert videos.endswith('LIMIT :per) AS x')
    assert 'OFFSET' not in (photos + videos).upper()
    assert 'x.text_fold <> :vehicle' in photos
    assert 'r.text_fold <> :vehicle' in videos
    assert reads.NEARBY_PER_PROBE == 50
    assert 't2.start_s <= m.end_s + CAST(:window AS real)' in reads.TOGETHER_VIDEOS.text
    assert 'x.text_fold <> :vehicle' in reads.TOGETHER_PHOTOS.text
