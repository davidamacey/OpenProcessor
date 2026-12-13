"""The sorts of the vehicle list: plate order without a search; with one count, time, clearness, and the nearest plate of
a fuzzy search (plan 15 section 4.5). The exact plate ranks before a plate that only looks like it, and the two stay two
entries. Offline; the statements are proved by ``tests/db/test_vehicle_analyst_plans.py`` (pending the wave run)."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from _plate_text_library import bound_library

from src.config.detection_profile import DetectionProfile
from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder
from src.domain.region_text import BoxTextQuery
from src.schemas.curation.library_vehicles import VehiclesQuery
from src.services.curation.region_text_search import ResolvedBoxText
from src.services.library import plate_text_filter, vehicles
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.UUID(int=9)
SESSION: Any = None


def _row(
    vehicle: str, sightings: int, last: str, *, rank: int = 1, conf: float = 0.5, **over: Any
) -> dict[str, Any]:
    row: dict[str, Any] = {
        'vehicle': vehicle,
        'sightings': sightings,
        'n': sightings,
        'first_seen': dt.datetime.fromisoformat('2020-01-01T00:00:00'),
        'last_seen': dt.datetime.fromisoformat(last),
        'has_places': False,
        'shown': vehicle,
        'rank': rank,
        'conf': conf,
        'cover_key': abs(hash(vehicle)) % 1000,
        'cover_image_id': uuid.UUID(int=4),
        'content_sha256': bytes.fromhex('ab' * 32),
        'imohash': b'\x00' * 16,
    }
    row.update(over)
    return row


PHOTOS = [
    _row('AB0123', 2, '2024-01-01T00:00:00', rank=3, conf=0.9),
    _row('ABD123', 9, '2022-01-01T00:00:00', rank=1, conf=0.4),
    _row('AB0I23', 5, '2023-01-01T00:00:00', rank=2, conf=0.7),
]
FOLDS = ('AB0123', 'ABD123', 'AB0I23')


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'resolved': [], 'stat_calls': []}

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def resolve(_s: Any, _p: Any, text: str, match: str) -> ResolvedBoxText:
        state['resolved'].append((text, match))
        return ResolvedBoxText(BoxTextQuery(folds=FOLDS), keys=('A80123',))

    async def profile(_s: Any, _p: Any) -> DetectionProfile:
        return DetectionProfile(name='plates')

    async def stats(
        _s: Any, kind: str, _w: Any, params: Any, selector: str, *, limit: int
    ) -> list[Any]:
        state['stat_calls'].append((kind, selector, dict(params), limit))
        return PHOTOS if kind == 'photo' else []

    async def scope(*_a: Any, **_k: Any) -> Any:
        from src.db.queries.library_filter import LibraryScope

        return LibraryScope(project_id=PROJECT, location_policy='store')

    async def covers(_s: Any, _p: Any, keys: Any) -> dict[int, PhotoRedaction]:
        return {k: PhotoRedaction() for k in keys}

    monkeypatch.setattr(vehicles, 'project_tx', tx)
    monkeypatch.setattr(vehicles, 'covers_by_key', covers)
    monkeypatch.setattr(vehicles.plate_text_filter, 'resolve', resolve)
    monkeypatch.setattr(vehicles.plate_text_filter, 'fold_profile', profile)
    monkeypatch.setattr(vehicles.reads, 'stats', stats)
    monkeypatch.setattr(vehicles.query, 'library_scope', scope)
    monkeypatch.setattr(vehicles, 'project_api_base', lambda: '/p')
    return state


async def _ids(sort: str, *, match: str = 'exact', q: str = 'AB0123', **kw: Any) -> list[str]:
    got = await vehicles.list_vehicles(
        SESSION, PROJECT, VehiclesQuery(q=q, match=match, sort=sort, **kw)
    )
    return [v.vehicle_id for v in got.vehicles]


@pytest.mark.asyncio
async def test_a_search_for_one_plate_lists_both_look_alikes_as_two_entries_the_exact_one_first(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT):
        ids = await _ids('plate')
    assert ids == ['AB0123', 'AB0I23', 'ABD123'], (
        'strict match first, then plate order; never merged'
    )
    assert search['resolved'] == [('AB0123', 'exact')]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('sort', 'expected'),
    [
        ('count', ['ABD123', 'AB0I23', 'AB0123']),
        ('last_seen', ['AB0123', 'AB0I23', 'ABD123']),
        ('first_seen', ['AB0123', 'AB0I23', 'ABD123']),
        ('confidence', ['AB0123', 'AB0I23', 'ABD123']),
    ],
)
async def test_each_aggregate_sort_orders_the_search(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch, sort: str, expected: list[str]
) -> None:
    with bound_library(monkeypatch, PROJECT):
        assert await _ids(sort) == expected


@pytest.mark.asyncio
async def test_closest_ranks_by_key_distance_then_by_the_distance_between_the_folds(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT):
        ids = await _ids('closest', match='fuzzy')
    assert ids == ['AB0123', 'AB0I23', 'ABD123'], (
        'all three share one key: the strict distance decides'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('sort', ['plate', 'count', 'last_seen', 'first_seen', 'confidence'])
async def test_a_keyset_walk_one_by_one_visits_every_entry_once_in_the_order_of_the_sort(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch, sort: str
) -> None:
    seen: list[str] = []
    cursor = None
    with bound_library(monkeypatch, PROJECT):
        whole = await _ids(sort)
        for _ in range(5):
            got = await vehicles.list_vehicles(
                SESSION,
                PROJECT,
                VehiclesQuery(q='AB0123', sort=sort, limit=1, cursor=cursor),
            )
            seen.extend(v.vehicle_id for v in got.vehicles)
            cursor = got.next_cursor
            if cursor is None:
                break
    assert seen == whole


@pytest.mark.asyncio
async def test_the_served_sorts_follow_the_list(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT):
        exact = await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(q='AB0123'))
        fuzzy = await vehicles.list_vehicles(
            SESSION, PROJECT, VehiclesQuery(q='AB0123', match='fuzzy')
        )
    ids = ['plate', 'count', 'last_seen', 'first_seen', 'confidence']
    assert [o['id'] for o in exact.sort_options] == ids
    assert [o['id'] for o in fuzzy.sort_options] == [*ids, 'closest']
    assert {o['id']: o['label'] for o in fuzzy.sort_options} == {
        'plate': 'Plate',
        'count': 'Most sightings',
        'last_seen': 'Last seen',
        'first_seen': 'First seen',
        'confidence': 'Clearest reading',
        'closest': 'Closest match',
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('query', 'code'),
    [
        (VehiclesQuery(sort='count'), 'vehicle_sort_needs_search'),
        (VehiclesQuery(sort='last_seen'), 'vehicle_sort_needs_search'),
        (VehiclesQuery(q='AB0123', sort='closest'), 'vehicle_sort_unavailable'),
    ],
)
async def test_a_sort_the_list_does_not_allow_is_refused(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch, query: VehiclesQuery, code: str
) -> None:
    with bound_library(monkeypatch, PROJECT), pytest.raises(RequestRejectedError) as caught:
        await vehicles.list_vehicles(SESSION, PROJECT, query)
    assert (caught.value.status_code, caught.value.detail['error']) == (400, code)
    assert search['stat_calls'] == []


@pytest.mark.asyncio
async def test_a_search_naming_more_than_the_cap_says_to_narrow_it(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    many = [_row(f'P{n:04d}', 1, '2024-01-01T00:00:00') for n in range(vehicles.NARROW_MAX + 1)]

    async def stats(*_a: Any, **_k: Any) -> list[Any]:
        return many

    monkeypatch.setattr(vehicles.reads, 'stats', stats)
    with bound_library(monkeypatch, PROJECT), pytest.raises(RequestRejectedError) as caught:
        await vehicles.list_vehicles(SESSION, PROJECT, VehiclesQuery(q='AB0123'))
    assert caught.value.detail['error'] == 'plate_text_too_many'


@pytest.mark.asyncio
async def test_the_search_selects_the_photos_by_fold_and_the_videos_by_key(
    search: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with bound_library(monkeypatch, PROJECT):
        await _ids('plate')
    (photo, video) = search['stat_calls']
    assert photo[1].startswith('bx.text_fold = ANY(')
    assert video[1].startswith('r.text_key = ANY(')
    assert ['A80123'] in video[2].values()
    assert list(FOLDS) in photo[2].values()
    assert photo[3] == video[3] == vehicles.NARROW_MAX + 1


def test_a_fold_binder_never_splices_the_text() -> None:
    binder = Binder(prefix='t')
    assert 'AB0123' not in binder.bind(['AB0123'], cast='text[]')
    assert plate_text_filter.TOO_MANY_SENTENCE.startswith('Too many')
