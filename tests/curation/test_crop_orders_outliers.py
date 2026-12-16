"""``order=outliers`` and ``order=diverse`` rank the matched pool by its vectors from the record,
scoped by the request's filter and visibility, count what could not be ranked, and fall back to the
plain sort when the pool cannot be ranked."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from fixtures.project_features import serve_features

from src.db.queries.item_filter import FilterScope
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.services.curation import crop_orders, diverse_order
from src.services.curation.clustering import outliers
from src.services.curation.selection.pool_fetch import PoolSpaceError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.db.repos.embedding_spaces import SpaceRow

PROJECT = uuid.uuid4()


@asynccontextmanager
async def _tx(_session: Any, project: uuid.UUID) -> AsyncIterator[None]:
    assert project == PROJECT
    yield


class _World:
    """What the record answers: the pool's total, the items that have a vector, the hydrated ids."""

    def __init__(self, *, total: int = 3, embedded: int = 3) -> None:
        self.total = total
        self.embedded = embedded
        self.wheres: list[str] = []
        self.counts: list[Any] = []
        self.hydrated: list[list[str]] = []


def _wire(monkeypatch: pytest.MonkeyPatch, world: _World) -> None:
    async def resolve_scope(_s: Any, _p: Any, _f: Any) -> FilterScope:
        return FilterScope()

    async def list_total(_s: Any, _p: Any, _f: Any, _scope: Any, where: Any, **_kw: Any) -> Total:
        world.wheres.append(where.where)
        return Total.exact(world.total)

    async def item_space(_s: Any, _p: Any) -> Any:
        return cast('SpaceRow', object())

    async def pool_count(_s: Any, _p: Any, _query: Any, *, cap: int) -> int:
        world.counts.append(cap)
        return min(world.embedded, cap)

    async def records(_s: Any, _p: Any, ids: list[str]) -> list[str]:
        world.hydrated.append(list(ids))
        return list(ids)

    monkeypatch.setattr(crop_orders, 'project_tx', _tx)
    monkeypatch.setattr(crop_orders, 'resolve_item_scope', resolve_scope)
    monkeypatch.setattr(crop_orders, 'list_total', list_total)
    monkeypatch.setattr(crop_orders, 'item_space', item_space)
    monkeypatch.setattr(crop_orders, 'pool_count', pool_count)
    monkeypatch.setattr(crop_orders, 'crop_records_by_wire_ids', records)
    monkeypatch.setattr(
        crop_orders, 'serialize_records', lambda records, **_kw: [{'crop_id': r} for r in records]
    )
    serve_features(monkeypatch, select_diverse=True)


async def _page(
    *,
    order: str = 'outliers',
    cluster_uid: str | None = None,
    include_test: bool = False,
    include_excluded: bool = False,
    k: int | None = None,
    item_filter: ItemFilter | None = None,
) -> Any:
    return await crop_orders.ordered_crops_page(
        cast('Any', None),
        project_id=PROJECT,
        include_test=include_test,
        include_excluded=include_excluded,
        order=order,
        cluster_uid=str(uuid.uuid4())
        if cluster_uid is None and order == 'outliers'
        else cluster_uid,
        item_filter=item_filter or ItemFilter(),
        limit=2,
        k=k,
    )


@pytest.mark.asyncio
async def test_the_farthest_members_come_first_from_the_records_distances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World()
    _wire(monkeypatch, world)
    calls: list[Any] = []

    async def distances(
        _s: Any, project: Any, _where: Any, *, current_count: Any
    ) -> dict[str, float]:
        calls.append((project, current_count))
        return {'a': 0.1, 'b': 0.9, 'c': 0.5}

    monkeypatch.setattr(outliers, 'compute_centroid_distances', distances)
    page = await _page()
    assert [c['crop_id'] for c in page['crops']] == ['b', 'c']
    assert world.hydrated == [['b', 'c']]
    assert page['total'] == 3
    assert calls == [(PROJECT, 3)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('include_test', 'include_excluded', 'hidden'),
    [(False, False, ('NOT s.holdout', 'NOT s.excluded')), (True, True, ())],
)
async def test_the_pool_keeps_the_requests_visibility(
    monkeypatch: pytest.MonkeyPatch,
    include_test: bool,
    include_excluded: bool,
    hidden: tuple[str, ...],
) -> None:
    world = _World()
    _wire(monkeypatch, world)
    monkeypatch.setattr(outliers, 'compute_centroid_distances', AsyncMock(return_value={}))
    await _page(include_test=include_test, include_excluded=include_excluded)
    (where,) = world.wheres
    assert all(clause in where for clause in hidden)
    assert ('s.holdout' in where) is (not include_test)
    assert ('s.excluded' in where) is (not include_excluded)


@pytest.mark.asyncio
async def test_the_page_counts_the_items_it_could_not_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(total=10, embedded=7)
    _wire(monkeypatch, world)
    monkeypatch.setattr(
        crop_orders, 'compute_diverse_order', AsyncMock(return_value=['a', 'b', 'c'])
    )
    page = await _page(order='diverse')
    assert (page['n_pool'], page['n_unembedded']) == (10, 3)
    # The ordering never embeds: it hands back the request that would.
    request = page['suggested_reprocess']
    assert request['scopes'] == ['embed']
    assert request['dry_run'] is True
    assert request['targets']['filter']['embedding_state'] == ['not_selected', 'deferred', 'failed']


@pytest.mark.asyncio
async def test_a_pool_with_a_vector_for_every_item_suggests_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, _World(total=3, embedded=3))
    monkeypatch.setattr(crop_orders, 'compute_diverse_order', AsyncMock(return_value=['a']))
    page = await _page(order='diverse')
    assert page['suggested_reprocess'] is None


@pytest.mark.asyncio
async def test_the_diverse_order_hands_k_and_the_pool_size_to_the_ranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, _World(total=6, embedded=6))
    ranker = AsyncMock(return_value=['a', 'b'])
    monkeypatch.setattr(crop_orders, 'compute_diverse_order', ranker)
    page = await _page(order='diverse', k=2)
    assert page['total'] == 2
    assert ranker.await_args is not None
    assert ranker.await_args.kwargs == {'current_count': 6, 'k': 2}


@pytest.mark.asyncio
async def test_a_pool_too_large_to_rank_falls_back_to_the_plain_sort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, _World())
    monkeypatch.setattr(outliers, 'compute_centroid_distances', AsyncMock(return_value=None))
    assert await _page() is None


@pytest.mark.asyncio
async def test_a_count_over_the_cap_is_refused_before_any_vector_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(total=5000, embedded=5000)
    _wire(monkeypatch, world)
    monkeypatch.setattr(outliers, '_MAX_MEMBERS', 2)
    ranker = AsyncMock(return_value={})
    monkeypatch.setattr(outliers, 'compute_centroid_distances', ranker)
    assert await _page() is None
    assert world.counts == [3]  # the cap plus one: the count stops there
    ranker.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_project_without_an_item_space_falls_back_to_the_plain_sort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, _World())

    async def no_space(_s: Any, _p: Any) -> SpaceRow:
        raise PoolSpaceError('none')

    monkeypatch.setattr(crop_orders, 'item_space', no_space)
    assert await _page() is None
    assert await _page(order='diverse') is None


@pytest.mark.asyncio
async def test_outliers_without_one_cluster_and_diverse_when_off_read_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World()
    _wire(monkeypatch, world)
    serve_features(monkeypatch, select_diverse=False)
    assert await _page(order='diverse') is None
    assert (
        await crop_orders.ordered_crops_page(
            cast('Any', None),
            project_id=PROJECT,
            include_test=False,
            include_excluded=False,
            order='outliers',
            cluster_uid=None,
            item_filter=ItemFilter(),
            limit=2,
            k=None,
        )
        is None
    )
    assert world.wheres == []
    assert world.hydrated == []


def test_the_diverse_cache_is_keyed_by_the_filter_and_k() -> None:
    from src.db.queries.item_filter import FilterSql

    a = diverse_order._cache_key(PROJECT, 'vec_a', FilterSql('s.x = :x', {'x': 1}), None)
    assert a != diverse_order._cache_key(PROJECT, 'vec_a', FilterSql('s.x = :x', {'x': 2}), None)
    assert a != diverse_order._cache_key(PROJECT, 'vec_a', FilterSql('s.x = :x', {'x': 1}), 3)
    assert a != diverse_order._cache_key(PROJECT, 'vec_b', FilterSql('s.x = :x', {'x': 1}), None)


@pytest.mark.asyncio
@pytest.mark.parametrize(('k', 'total'), [(2, 2), (None, 6)])
async def test_diverse_honors_k_over_the_pool_of_the_record(
    monkeypatch: pytest.MonkeyPatch, k: int | None, total: int
) -> None:
    import numpy as np

    from src.services.curation.selection.pool_fetch import PoolRead

    _wire(monkeypatch, _World(total=6, embedded=6))
    diverse_order._ORDER_CACHE.clear()
    ids = [f'c{i}' for i in range(6)]
    matrix = np.random.default_rng(0).normal(size=(6, 8)).astype(np.float32)

    async def space(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(vector_table='vec_items')

    async def pool(_s: Any, _p: Any, _q: Any, *, cap: int) -> PoolRead:
        return PoolRead(ids, matrix, False)

    monkeypatch.setattr(diverse_order, 'item_space', space)
    monkeypatch.setattr(diverse_order, 'fetch_pool', pool)
    page = await _page(order='diverse', k=k)
    assert (page['method'], page['total'], page['n_pool']) == ('diverse', total, 6)
    assert len(page['crops']) == min(2, total)
    diverse_order._ORDER_CACHE.clear()
