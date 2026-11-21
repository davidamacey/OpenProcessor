"""The outlier ranking of ``src/services/curation/clustering/outliers.py`` reads the members' vectors
from the record (the vector stream) and ranks them by distance from their centroid."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

import src.services.curation.clustering.outliers as outliers_mod
from src.db.queries.item_filter import FilterSql
from src.db.repos.vector_stream import VectorBlock
from src.services.curation.clustering.outliers import (
    compute_centroid_distances,
    compute_outlier_order,
    make_cache_key,
)
from src.services.curation.selection import pool_fetch


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
WHERE = FilterSql('s.cluster_uid = :cluster_uid', {'cluster_uid': 'c-1'})


@dataclass
class _Space:
    vector_table: str = 'vec.v7_i_pe_main'
    dim: int = 3
    space_key: str = 'pe'


class _Record:
    """The record as the stream sees it: the members' vectors, and the calls made to read them."""

    def __init__(self, members: dict[uuid.UUID, list[float]]) -> None:
        self.members = members
        self.streams: list[dict[str, Any]] = []

    async def stream(self, _s: Any, project: Any, **kw: Any) -> AsyncIterator[VectorBlock]:
        self.streams.append({'project': project, **kw})
        rows = list(self.members.items())
        if kw.get('limit') is not None:
            rows = rows[: kw['limit']]
        if rows:
            matrix = np.array([v for _, v in rows], dtype=np.float32)
            yield VectorBlock(list(range(len(rows))), [k for k, _ in rows], matrix)

    async def count(self, _s: Any, _p: Any, **kw: Any) -> int:
        return min(len(self.members), kw['cap'])


def _install(monkeypatch: pytest.MonkeyPatch, record: _Record) -> None:
    async def space(_s: Any, _p: Any, _t: Any) -> _Space:
        return _Space()

    async def nothing_missing(*_a: Any, **_k: Any) -> list[Any]:
        return []

    monkeypatch.setattr(pool_fetch, 'get_primary_space', space)
    monkeypatch.setattr(pool_fetch, 'missing_vector_tables', nothing_missing)
    monkeypatch.setattr(pool_fetch, 'stream_item_vectors', record.stream)
    monkeypatch.setattr(pool_fetch, 'count_filtered', record.count)


def _ids(n: int) -> list[uuid.UUID]:
    return [uuid.UUID(int=i + 1) for i in range(n)]


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    outliers_mod._CACHE.clear()


def test_make_cache_key_is_stable_regardless_of_param_order() -> None:
    k1 = make_cache_key(PROJECT, 't', FilterSql('x', {'a': 1, 'b': 2}))
    k2 = make_cache_key(PROJECT, 't', FilterSql('x', {'b': 2, 'a': 1}))
    assert k1 == k2


def test_make_cache_key_differs_across_project_table_or_filter() -> None:
    base = make_cache_key(PROJECT, 't', FilterSql('x', {'a': 1}))
    assert make_cache_key(uuid.uuid4(), 't', FilterSql('x', {'a': 1})) != base
    assert make_cache_key(PROJECT, 'other', FilterSql('x', {'a': 1})) != base
    assert make_cache_key(PROJECT, 't', FilterSql('y', {'a': 1})) != base
    assert make_cache_key(PROJECT, 't', FilterSql('x', {'a': 2})) != base


@pytest.mark.asyncio
async def test_planted_far_member_ranks_first(monkeypatch: pytest.MonkeyPatch) -> None:
    # Four members tightly clustered around [1, 0, 0], one planted far
    # away near [0, 1, 0] — cosine-farthest from the centroid.
    a, b, c, far = _ids(4)
    _install(
        monkeypatch,
        _Record(
            {a: [1.0, 0.01, 0.0], b: [1.0, -0.01, 0.0], c: [0.99, 0.0, 0.01], far: [0.0, 1.0, 0.0]}
        ),
    )
    order = await compute_outlier_order(cast('Any', None), PROJECT, WHERE)
    assert order is not None
    assert order[0] == str(far)
    assert set(order) == {str(i) for i in (a, b, c, far)}


@pytest.mark.asyncio
async def test_outlier_distances_match_the_centroid_distance_of_the_stored_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(30, 3)).astype(np.float32)
    ids = _ids(30)
    _install(monkeypatch, _Record({k: v.tolist() for k, v in zip(ids, vectors, strict=True)}))
    got = await compute_centroid_distances(cast('Any', None), PROJECT, WHERE)
    assert got is not None
    xn = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    centroid = xn.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    expected = dict(zip((str(i) for i in ids), (1.0 - xn @ centroid).tolist(), strict=True))
    assert sorted(got) == sorted(expected)
    for crop_id, dist in expected.items():
        assert got[crop_id] == pytest.approx(dist, abs=1e-6)


@pytest.mark.asyncio
async def test_the_read_is_the_projects_vector_table_under_the_given_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record({_ids(1)[0]: [1.0, 0.0, 0.0]})
    _install(monkeypatch, record)
    await compute_centroid_distances(cast('Any', None), PROJECT, WHERE)
    (seen,) = record.streams
    assert seen['project'] == PROJECT
    assert (seen['table'], seen['dim']) == ('vec.v7_i_pe_main', 3)
    assert seen['where'] == WHERE.where
    assert seen['params'] == WHERE.params


@pytest.mark.asyncio
async def test_single_member_cluster_returns_that_one_id(monkeypatch: pytest.MonkeyPatch) -> None:
    (only,) = _ids(1)
    _install(monkeypatch, _Record({only: [1.0, 0.0, 0.0]}))
    assert await compute_outlier_order(cast('Any', None), PROJECT, WHERE) == [str(only)]


@pytest.mark.asyncio
async def test_empty_cluster_returns_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _Record({}))
    assert await compute_outlier_order(cast('Any', None), PROJECT, WHERE) == []


@pytest.mark.asyncio
async def test_too_large_cluster_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(outliers_mod, '_MAX_MEMBERS', 2)
    _install(monkeypatch, _Record({k: [1.0, 0.0, 0.0] for k in _ids(5)}))
    assert await compute_outlier_order(cast('Any', None), PROJECT, WHERE) is None


@pytest.mark.asyncio
async def test_cached_order_reused_when_count_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = _ids(2)
    record = _Record({a: [1.0, 0.0, 0.0], b: [0.0, 1.0, 0.0]})
    _install(monkeypatch, record)
    first = await compute_outlier_order(cast('Any', None), PROJECT, WHERE, current_count=2)
    assert len(record.streams) == 1

    # A second read would show in the calls: the cache must answer.
    second = await compute_outlier_order(cast('Any', None), PROJECT, WHERE, current_count=2)
    assert second == first
    assert len(record.streams) == 1


@pytest.mark.asyncio
async def test_cache_invalidated_when_member_count_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a, b, c = _ids(3)
    record = _Record({a: [1.0, 0.0, 0.0], b: [0.0, 1.0, 0.0]})
    _install(monkeypatch, record)
    await compute_outlier_order(cast('Any', None), PROJECT, WHERE, current_count=2)

    record.members[c] = [0.0, 0.0, 1.0]
    second = await compute_outlier_order(cast('Any', None), PROJECT, WHERE, current_count=3)
    assert second is not None
    assert set(second) == {str(i) for i in (a, b, c)}
    assert len(record.streams) == 2


@pytest.mark.asyncio
async def test_a_filter_of_another_project_does_not_share_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _Record({_ids(1)[0]: [1.0, 0.0, 0.0]})
    _install(monkeypatch, record)
    await compute_outlier_order(cast('Any', None), PROJECT, WHERE, current_count=1)
    await compute_outlier_order(cast('Any', None), uuid.uuid4(), WHERE, current_count=1)
    assert len(record.streams) == 2


@pytest.mark.asyncio
async def test_too_large_cluster_never_reads_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """The count-first check must skip the read entirely (not just stop it early) when the pool is
    already known to be too large."""
    monkeypatch.setattr(outliers_mod, '_MAX_MEMBERS', 2)
    record = _Record({k: [1.0, 0.0, 0.0] for k in _ids(500)})
    _install(monkeypatch, record)
    assert await compute_outlier_order(cast('Any', None), PROJECT, WHERE) is None
    assert record.streams == []


@pytest.mark.asyncio
async def test_a_project_without_an_item_space_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_space(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(pool_fetch, 'get_primary_space', no_space)
    with pytest.raises(pool_fetch.PoolSpaceError):
        await compute_outlier_order(cast('Any', None), PROJECT, WHERE)
