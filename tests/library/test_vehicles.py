"""The library's vehicles (offline: the statements are proved by
``tests/db/test_plate_text_library_search_plans.py``, pending the wave run)."""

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
from src.schemas.curation.library_vehicles import VehiclePhotosQuery, VehiclesQuery
from src.schemas.curation.privacy_display import RedactBox
from src.services.curation.list_cursor import CursorError
from src.services.library import vehicles
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.UUID(int=9)
IMAGE = uuid.UUID(int=4)
SESSION: Any = None


def _row(vehicle: str = 'AB123CD', n: int = 3, **over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        'vehicle': vehicle,
        'n': n,
        'first_seen': dt.datetime.fromisoformat('2019-06-14T18:22:05'),
        'last_seen': dt.datetime.fromisoformat('2024-03-02T09:10:00'),
        'last_key': dt.datetime.fromisoformat('2024-03-02T09:10:00'),
        'shown': 'AB-123-CD',
        'cover_key': 41,
        'cover_image_id': IMAGE,
        'content_sha256': bytes.fromhex('ab' * 32),
        'imohash': b'\x00' * 16,
    }
    row.update(over)
    return row


def test_the_statement_groups_live_readings_by_fold_and_keeps_the_clearest_as_cover() -> None:
    sql = reads.vehicles_sql(['s.project_id = :p'], None, 'count', after=False)
    assert 'GROUP BY bx.text_fold' in sql
    assert "bx.state <> 'rejected'" in sql
    assert 'count(DISTINCT s.photo_key)' in sql
    assert reads.CLEAREST in sql
    assert 'OFFSET' not in sql.upper()
    assert sql.endswith('ORDER BY c.n DESC, c.vehicle ASC LIMIT :lim')
    assert 'after_value' not in sql


def test_the_keyset_is_written_on_the_grouped_rows_in_both_orders() -> None:
    by_count = reads.vehicles_sql(['x'], None, 'count', after=True)
    assert (
        'WHERE c.n < :after_value OR (c.n = :after_value AND c.vehicle > :after_vehicle)'
        in by_count
    )
    seen = reads.vehicles_sql(['x'], None, 'last_seen', after=True)
    assert 'c.last_key < :after_value' in seen
    assert 'ORDER BY c.last_key DESC, c.vehicle ASC' in seen


def test_a_text_test_narrows_the_boxes_before_the_grouping() -> None:
    sql = reads.vehicles_sql(['x'], 'bx.text_fold = ANY(:v)', 'count', after=False)
    assert sql.index('bx.text_fold = ANY(:v)') < sql.index('GROUP BY')


@pytest.mark.parametrize('sort', ['count', 'last_seen'])
def test_a_cursor_resumes_after_the_last_row_of_the_page(sort: str) -> None:
    row = _row('ZZ99ZZ', 7)
    cursor = vehicles._cursor_of(row, sort)  # type: ignore[arg-type]
    after = vehicles._after(cursor, sort)  # type: ignore[arg-type]
    assert after is not None
    assert after[1] == 'ZZ99ZZ'
    assert after[0] == (7 if sort == 'count' else row['last_key'])


def test_a_cursor_of_the_other_order_or_garbage_is_refused() -> None:
    cursor = vehicles._cursor_of(_row(), 'count')
    with pytest.raises(CursorError):
        vehicles._after(cursor, 'last_seen')
    with pytest.raises(CursorError):
        vehicles._after('garbage', 'count')


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'rows': [], 'asked': [], 'covers_asked': [], 'covered': {}}

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def fake_vehicles(
        _s: Any, where: Any, params: Any, test: Any, sort: Any, **kw: Any
    ) -> Any:
        state['asked'].append((tuple(where), dict(params), test, sort, kw))
        return state['rows']

    async def scope(*_a: Any, **_k: Any) -> Any:
        from src.db.queries.library_filter import LibraryScope

        return LibraryScope(project_id=PROJECT, location_policy='store')

    async def covers(_s: Any, _p: Any, keys: Any) -> dict[int, PhotoRedaction]:
        state['covers_asked'].append(list(keys))
        return {k: state['covered'].get(k, PhotoRedaction()) for k in keys}

    monkeypatch.setattr(vehicles, 'project_tx', tx)
    monkeypatch.setattr(vehicles, 'covers_by_key', covers)
    monkeypatch.setattr(vehicles.reads, 'vehicles', fake_vehicles)
    monkeypatch.setattr(vehicles.query, 'library_scope', scope)
    monkeypatch.setattr(vehicles, 'project_api_base', lambda: '/p')
    return state


@pytest.mark.asyncio
async def test_a_page_holds_the_limit_and_the_cursor_of_its_last_row(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['rows'] = [_row('A1', 5), _row('B2', 4), _row('C3', 3)]
    with bound_library(monkeypatch, PROJECT):
        got = await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(limit=2))
    assert [v.vehicle_id for v in got.vehicles] == ['A1', 'B2']
    assert got.next_cursor is not None
    assert served['asked'][0][4]['limit'] == 3, 'one more than the page says there is a next page'
    assert got.vehicles[0].cover_thumbnail_url.startswith(f'/p/images/{IMAGE.hex}/thumbnail?c=')
    assert got.vehicles[0].first_seen == '2019-06-14T18:22:05'


@pytest.mark.asyncio
async def test_a_page_serves_the_boxes_of_each_cover_from_one_batched_read(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    plate = RedactBox(kind='plate', style='cover', box=[0.4, 0.5, 0.6, 0.6])
    served['rows'] = [_row('A1', cover_key=41), _row('B2', cover_key=42), _row('C3', cover_key=43)]
    served['covered'] = {41: PhotoRedaction((plate,)), 42: PhotoRedaction(pending=True)}
    with bound_library(monkeypatch, PROJECT):
        got = await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(limit=2))
    assert served['covers_asked'] == [[41, 42]], (
        'one read for the page, and only the covers it serves'
    )
    first, second = got.vehicles
    assert (first.redact, first.redact_pending) == ([plate], False)
    assert (second.redact, second.redact_pending) == ([], True)


@pytest.mark.asyncio
async def test_the_last_page_has_no_cursor(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['rows'] = [_row('A1')]
    with bound_library(monkeypatch, PROJECT):
        got = await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(limit=2))
    assert got.next_cursor is None


@pytest.mark.asyncio
@pytest.mark.parametrize('how', ['row', 'ceiling'])
async def test_every_vehicle_read_is_400_plate_text_off_while_the_mode_is_off(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    with bound_library(monkeypatch, PROJECT) as library:
        if how == 'row':
            library['row'] = 'off'
        else:
            monkeypatch.setenv('OP_PLATE_TEXT_MAX_MODE', 'off')
        for call in (
            vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery()),
            vehicles.get_vehicle(SESSION, PROJECT, 'AB123CD'),
            vehicles.vehicle_photos(SESSION, PROJECT, 'AB123CD', VehiclePhotosQuery()),
        ):
            with pytest.raises(RequestRejectedError) as caught:
                await call
            assert caught.value.status_code == 400
            assert caught.value.detail['error'] == 'plate_text_off'
    assert served['asked'] == []


@pytest.mark.asyncio
async def test_the_q_filter_is_the_plate_search_folded_and_bound(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.domain.region_text import BoxTextQuery
    from src.services.curation.region_text_search import ResolvedBoxText

    seen: list[tuple[str, str]] = []

    async def resolve(_s: Any, _p: Any, text: str, match: str) -> ResolvedBoxText:
        seen.append((text, match))
        return ResolvedBoxText(BoxTextQuery(folds=('AB123',)))

    monkeypatch.setattr(vehicles.plate_text_filter, 'resolve', resolve)
    with bound_library(monkeypatch, PROJECT):
        await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(q='ab-123', match='fuzzy'))
    assert seen == [('ab-123', 'fuzzy')]
    _where, params, test, _sort, _kw = served['asked'][0]
    assert test is not None
    assert test.startswith('bx.text_fold = ANY(CAST(:veh')
    assert ['AB123'] in params.values()
    assert 'AB123' not in test, 'the text is bound, never spliced'


@pytest.mark.asyncio
async def test_a_vehicle_no_visible_photo_holds_is_404(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT), pytest.raises(RequestRejectedError) as caught:
        await vehicles.get_vehicle(SESSION, PROJECT, 'NOPE')
    assert (caught.value.status_code, caught.value.detail['error']) == (404, 'vehicle_not_found')


@pytest.mark.asyncio
async def test_the_header_reads_one_vehicle_by_its_fold(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    served['rows'] = [_row('AB123CD', 14)]
    with bound_library(monkeypatch, PROJECT):
        got = await vehicles.get_vehicle(SESSION, PROJECT, 'AB123CD')
    assert (got.vehicle_id, got.photo_count) == ('AB123CD', 14)
    _where, params, _test, sort, kw = served['asked'][0]
    assert (sort, kw['limit'], kw['after']) == ('count', 1, None)
    assert ['AB123CD'] in params.values()


_ROUTES = [
    ('/curation/projects/{project}/library/vehicles', 'GET'),
    ('/curation/projects/{project}/library/vehicles/{vehicle_id}', 'GET'),
    ('/curation/projects/{project}/library/vehicles/{vehicle_id}/photos', 'GET'),
]


@pytest.mark.parametrize(('path', 'method'), _ROUTES)
def test_each_route_is_a_member_read_route_of_the_library(path: str, method: str) -> None:
    served_by = {(m, r.path) for r in api_routes(app) for m in r.methods}
    assert (method, path) in served_by
    klass = route_class(method, path)
    assert klass == 'member'
    assert required_scope(klass, method, path) == 'library.read'


def test_no_share_route_serves_vehicles() -> None:
    """A share carries a photo's plate text only through its own switch; the vehicle list is no share view."""
    shared = [
        r.path
        for r in api_routes(app)
        if ('vehicles' in r.path and '/shared' in r.path)
        or ('vehicles' in r.path and '/share' in r.path)
    ]
    assert shared == []
