"""The library's vehicles: the list in plate order, a search with its sorts, the header and the routes (offline: the
statements are proved by ``tests/db/test_vehicle_analyst_plans.py``, pending the wave run)."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from _plate_text_library import bound_library
from _route_helpers import api_routes

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_vehicle_reads as reads
from src.main import app
from src.routers._access import required_scope, route_class
from src.schemas.curation.library_vehicles import VehiclesQuery
from src.schemas.curation.privacy_display import RedactBox
from src.services.curation.list_cursor import CursorError
from src.services.library import sightings, vehicles
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.UUID(int=9)
IMAGE = uuid.UUID(int=4)
SESSION: Any = None
FIRST = dt.datetime.fromisoformat('2019-06-14T18:22:05')
LAST = dt.datetime.fromisoformat('2024-03-02T09:10:00')


def _row(vehicle: str = 'AB123CD', sightings: int = 3, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'vehicle': vehicle,
        'sightings': sightings,
        'n': sightings,
        'first_seen': FIRST,
        'last_seen': LAST,
        'has_places': True,
        'shown': 'AB-123-CD',
        'rank': 2,
        'conf': 0.9,
        'cover_key': 41,
        'cover_image_id': IMAGE,
        'content_sha256': bytes.fromhex('ab' * 32),
        'imohash': b'\x00' * 16,
    }
    row.update(over)
    return row


def test_the_photo_statement_groups_live_readings_by_fold_and_keeps_the_clearest_as_cover() -> None:
    sql = reads.stats_sql('photo', ['s.project_id = :p'], 'bx.text_fold = ANY(:f)')
    assert 'GROUP BY bx.text_fold' in sql
    assert "bx.state <> 'rejected'" in sql
    assert 'count(DISTINCT s.photo_key)' in sql
    assert reads.CLEAREST in sql
    assert 'OFFSET' not in sql.upper()
    assert sql.index('bx.text_fold = ANY(:f)') < sql.index('GROUP BY')


def test_a_photo_sighting_is_counted_by_the_state_row_which_a_typed_plate_has_too() -> None:
    """A plate a person typed has a ``box_state`` row and no ``box_key``; ``count(DISTINCT)`` ignores nulls."""
    sql = reads.stats_sql('photo', ['s.project_id = :p'], 'bx.text_fold = ANY(:f)')
    assert 'count(DISTINCT bx.box_row_key) AS sightings' in sql


def test_the_video_statement_reads_the_plates_of_the_tracks_of_visible_videos() -> None:
    sql = reads.stats_sql('video', ['s.project_id = :p'], 'r.text_key = ANY(:k)')
    assert "r.source = 'region'" in sql
    assert 'JOIN video_still_boxes r ON r.photo_key = s.photo_key' in sql
    assert 'GROUP BY r.text_fold' in sql
    assert reads.VIDEO_CLEAREST in sql


def test_the_fold_page_is_a_walk_of_the_fold_index_with_the_visibility_as_a_semi_join() -> None:
    sql = reads.fold_page_sql('photo', ['s.hidden = false'], after=True)
    assert 'bx.text_fold > :after' in sql
    assert sql.endswith('GROUP BY bx.text_fold ORDER BY bx.text_fold LIMIT :lim')
    assert 'EXISTS (SELECT 1 FROM items i JOIN photo_state s' in sql
    assert 'OFFSET' not in sql.upper()
    video = reads.fold_page_sql('video', ['s.hidden = false'], after=False)
    assert 'r.text_fold >' not in video
    assert video.endswith('GROUP BY r.text_fold ORDER BY r.text_fold LIMIT :lim')


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'pages': {'photo': [], 'video': []},
        'photo_rows': [],
        'video_rows': [],
        'page_calls': [],
        'stat_calls': [],
        'covers_asked': [],
        'covered': {},
    }

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def fold_page(_s: Any, kind: str, _where: Any, _params: Any, **kw: Any) -> list[str]:
        state['page_calls'].append((kind, kw['after'], kw['limit']))
        return [f for f in state['pages'][kind] if kw['after'] is None or f > kw['after']][
            : kw['limit']
        ]

    async def stats(
        _s: Any, kind: str, _where: Any, params: Any, selector: str, *, limit: int
    ) -> list[dict[str, Any]]:
        state['stat_calls'].append((kind, selector, dict(params), limit))
        return state[f'{kind}_rows']

    async def scope(*_a: Any, **_k: Any) -> Any:
        from src.db.queries.library_filter import LibraryScope

        return LibraryScope(project_id=PROJECT, location_policy='store')

    async def covers(_s: Any, _p: Any, keys: Any) -> dict[int, PhotoRedaction]:
        state['covers_asked'].append(list(keys))
        return {k: state['covered'].get(k, PhotoRedaction()) for k in keys}

    monkeypatch.setattr(vehicles, 'project_tx', tx)
    monkeypatch.setattr(sightings, 'project_tx', tx)
    monkeypatch.setattr(vehicles, 'covers_by_key', covers)
    monkeypatch.setattr(vehicles.reads, 'fold_page', fold_page)
    monkeypatch.setattr(vehicles.reads, 'stats', stats)
    monkeypatch.setattr(vehicles.query, 'library_scope', scope)
    monkeypatch.setattr(vehicles, 'project_api_base', lambda: '/p')
    return state


@pytest.mark.asyncio
async def test_the_unnarrowed_list_is_a_page_of_folds_then_the_statistics_of_that_page(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['pages'] = {'photo': ['A1', 'B2', 'C3'], 'video': ['B2', 'D4']}
    served['photo_rows'] = [_row('A1', 5), _row('B2', 4), _row('C3', 1)]
    served['video_rows'] = [_row('B2', 2, n=1, cover_key=77, rank=1)]
    with bound_library(monkeypatch, PROJECT):
        got = await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(limit=2))
    assert got.sort_options == [{'id': 'plate', 'label': 'Plate'}]
    assert [v.vehicle_id for v in got.vehicles] == ['A1', 'B2']
    assert got.next_cursor is not None
    assert served['page_calls'] == [('photo', None, 3), ('video', None, 3)]
    kinds = [c[0] for c in served['stat_calls']]
    assert kinds == ['photo', 'video']
    assert all(c[3] == 3 for c in served['stat_calls']), 'the statistics are of the page alone'
    assert ['A1', 'B2', 'C3'] in served['stat_calls'][0][2].values()
    by_id = {v.vehicle_id: v for v in got.vehicles}
    assert (by_id['B2'].sighting_count, by_id['B2'].photo_count, by_id['B2'].video_count) == (
        6,
        4,
        1,
    )
    assert by_id['B2'].cover_kind == 'photo', (
        'a photo wins a tie of clearness, and a clearer reading wins'
    )
    assert by_id['A1'].clearness == 'both_readers'
    assert by_id['A1'].has_places is True
    assert by_id['A1'].cover_thumbnail_url.startswith(f'/p/images/{IMAGE.hex}/thumbnail?c=')
    assert by_id['A1'].first_seen == '2019-06-14T18:22:05'


@pytest.mark.asyncio
async def test_the_next_page_of_the_plate_list_walks_on_from_the_last_fold(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['pages'] = {'photo': ['A1', 'B2', 'C3'], 'video': []}
    served['photo_rows'] = [_row('A1'), _row('B2'), _row('C3')]
    with bound_library(monkeypatch, PROJECT):
        first = await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(limit=2))
        served['photo_rows'] = [_row('C3')]
        second = await vehicles.list_vehicles(
            SESSION, PROJECT, VehiclesQuery(limit=2, cursor=first.next_cursor)
        )
    assert [v.vehicle_id for v in second.vehicles] == ['C3']
    assert second.next_cursor is None
    assert served['page_calls'][-2:] == [('photo', 'B2', 3), ('video', 'B2', 3)]


@pytest.mark.asyncio
async def test_a_cover_of_each_vehicle_is_one_batched_read(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    plate = RedactBox(kind='plate', style='cover', box=[0.4, 0.5, 0.6, 0.6])
    served['pages'] = {'photo': ['A1', 'B2', 'C3'], 'video': []}
    served['photo_rows'] = [
        _row('A1', cover_key=41),
        _row('B2', cover_key=42),
        _row('C3', cover_key=43),
    ]
    served['covered'] = {41: PhotoRedaction((plate,)), 42: PhotoRedaction(pending=True)}
    with bound_library(monkeypatch, PROJECT):
        got = await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(limit=2))
    assert served['covers_asked'] == [[41, 42]]
    first, second = got.vehicles
    assert (first.redact, first.redact_pending) == ([plate], False)
    assert (second.redact, second.redact_pending) == ([], True)


@pytest.mark.asyncio
@pytest.mark.parametrize('how', ['row', 'ceiling'])
async def test_every_vehicle_read_is_400_plate_text_off_while_the_mode_is_off(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    from src.schemas.curation.library_vehicles import (
        VehicleMapQuery,
        VehicleNearbyQuery,
        VehicleSightingsQuery,
        VehicleTogetherQuery,
    )

    with bound_library(monkeypatch, PROJECT) as library:
        if how == 'row':
            library['row'] = 'off'
        else:
            monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
        for call in (
            vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery()),
            vehicles.get_vehicle(SESSION, PROJECT, 'AB123CD'),
            sightings.vehicle_sightings(SESSION, PROJECT, 'AB123CD', VehicleSightingsQuery()),
            sightings.vehicle_map(SESSION, PROJECT, 'AB123CD', VehicleMapQuery()),
            sightings.vehicle_together(SESSION, PROJECT, 'AB123CD', VehicleTogetherQuery()),
            sightings.vehicle_nearby(SESSION, PROJECT, 'AB123CD', VehicleNearbyQuery()),
        ):
            with pytest.raises(RequestRejectedError) as caught:
                await call
            assert caught.value.status_code == 400
            assert caught.value.detail['error'] == 'plate_text_off'
    assert served['stat_calls'] == [] == served['page_calls']


@pytest.mark.asyncio
async def test_a_vehicle_no_visible_photo_or_video_holds_is_404(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT), pytest.raises(RequestRejectedError) as caught:
        await vehicles.get_vehicle(SESSION, PROJECT, 'NOPE')
    assert (caught.value.status_code, caught.value.detail['error']) == (404, 'vehicle_not_found')


@pytest.mark.asyncio
async def test_the_header_reads_one_vehicle_by_its_strict_fold_in_photos_and_videos(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['photo_rows'] = [_row('AB123CD', 14)]
    served['video_rows'] = [_row('AB123CD', 2, n=2, cover_key=88, rank=3)]
    with bound_library(monkeypatch, PROJECT):
        got = await vehicles.get_vehicle(SESSION, PROJECT, 'AB123CD')
    assert (got.vehicle_id, got.photo_count, got.video_count, got.sighting_count) == (
        'AB123CD',
        14,
        2,
        16,
    )
    assert (got.cover_kind, got.clearness) == ('video', 'typed'), 'the clearer reading is the cover'
    (photo, video) = served['stat_calls']
    assert photo[1].startswith('bx.text_fold = ANY(')
    assert video[1].startswith('r.text_fold = ANY(')
    assert ['AB123CD'] in photo[2].values()


def test_a_cursor_of_another_order_or_garbage_is_refused() -> None:
    with pytest.raises(CursorError):
        vehicles._resume('garbage', 'plate')


_ROUTES = [
    '/curation/projects/{project}/library/vehicles',
    '/curation/projects/{project}/library/vehicles/{vehicle_id}',
    '/curation/projects/{project}/library/vehicles/{vehicle_id}/sightings',
    '/curation/projects/{project}/library/vehicles/{vehicle_id}/map',
    '/curation/projects/{project}/library/vehicles/{vehicle_id}/together',
    '/curation/projects/{project}/library/vehicles/{vehicle_id}/nearby',
    '/curation/projects/{project}/library/videos/{image_id}/plates',
    '/curation/projects/{project}/library/videos/{image_id}/still',
]


@pytest.mark.parametrize('path', _ROUTES)
def test_each_route_is_a_member_read_route_of_the_library(path: str) -> None:
    served_by = {(m, r.path) for r in api_routes(app) for m in r.methods}
    assert ('GET', path) in served_by
    klass = route_class('GET', path)
    assert klass == 'member'
    assert required_scope(klass, 'GET', path) == 'library.read'


def test_the_photos_route_of_a_vehicle_is_gone_for_the_sightings_route() -> None:
    paths = {r.path for r in api_routes(app)}
    assert not [p for p in paths if p.endswith('/vehicles/{vehicle_id}/photos')]


def test_no_share_route_serves_vehicles() -> None:
    """A share carries a photo's plate text only through its own switch; the vehicle list is no share view."""
    shared = [
        r.path
        for r in api_routes(app)
        if ('vehicles' in r.path and '/shared' in r.path)
        or ('vehicles' in r.path and '/share' in r.path)
    ]
    assert shared == []
