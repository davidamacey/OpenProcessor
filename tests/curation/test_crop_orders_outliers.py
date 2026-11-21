"""``order=outliers`` ranks the cluster's members by their vectors from the record, scoped by the
request's filter and visibility, and falls back to the plain sort when the pool cannot be ranked."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest

from src.db.queries.item_filter import FilterSql
from src.domain.item_filter import ItemFilter
from src.services.curation import crop_orders
from src.services.curation.clustering import outliers
from src.services.curation.selection.pool_fetch import PoolSpaceError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
WHERE = FilterSql('s.x = :x', {'x': 1})


@asynccontextmanager
async def _tx(_session: Any, project: uuid.UUID) -> AsyncIterator[None]:
    assert project == PROJECT
    yield


async def _fetch(_: Any, ids: list[str]) -> list[dict[str, Any]]:
    return [{'crop_id': i} for i in ids]


def _wire(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    async def pool_where(_s: Any, _p: Any, scope: Any) -> FilterSql:
        seen['scope'] = scope
        return WHERE

    async def field() -> str:
        return 'pe_embedding'

    monkeypatch.setattr(crop_orders, 'project_tx', _tx)
    monkeypatch.setattr(crop_orders, 'pool_where', pool_where)
    monkeypatch.setattr(crop_orders, 'item_vector_field', field)
    monkeypatch.setattr(
        crop_orders,
        'embedding_pool_query_and_count',
        AsyncMock(return_value=({'match_all': {}}, 3)),
    )


async def _page(*, include_test: bool = False, include_excluded: bool = False) -> Any:
    return await crop_orders.ordered_crops_page(
        AsyncMock(),
        cast('Any', None),
        project_id=PROJECT,
        include_test=include_test,
        include_excluded=include_excluded,
        index='items',
        order='outliers',
        query_clause={'match_all': {}},
        cluster_uid=str(uuid.uuid4()),
        item_filter=ItemFilter(),
        cursor=None,
        limit=2,
        k=None,
        n_pool=3,
        fetch_items=_fetch,
    )


@pytest.mark.asyncio
async def test_the_farthest_members_come_first_from_the_records_distances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}
    _wire(monkeypatch, seen)
    calls: list[tuple[Any, ...]] = []

    async def distances(
        _s: Any, project: Any, where: Any, *, current_count: Any
    ) -> dict[str, float]:
        calls.append((project, where, current_count))
        return {'a': 0.1, 'b': 0.9, 'c': 0.5}

    monkeypatch.setattr(outliers, 'compute_centroid_distances', distances)
    page = await _page()
    assert [c['crop_id'] for c in page['crops']] == ['b', 'c']
    assert page['total'] == 3
    assert calls == [(PROJECT, WHERE, 3)]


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
    seen: dict[str, Any] = {}
    _wire(monkeypatch, seen)
    monkeypatch.setattr(outliers, 'compute_centroid_distances', AsyncMock(return_value={}))
    await _page(include_test=include_test, include_excluded=include_excluded)
    assert set(seen['scope'].extra) == set(hidden)


@pytest.mark.asyncio
async def test_a_pool_too_large_to_rank_falls_back_to_the_plain_sort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, {})
    monkeypatch.setattr(outliers, 'compute_centroid_distances', AsyncMock(return_value=None))
    assert await _page() is None


@pytest.mark.asyncio
async def test_a_project_without_an_item_space_falls_back_to_the_plain_sort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, {})
    monkeypatch.setattr(
        outliers, 'compute_centroid_distances', AsyncMock(side_effect=PoolSpaceError('none'))
    )
    assert await _page() is None
