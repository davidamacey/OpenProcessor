"""``/clusters`` on the core library: the kept routes keep their wire, the six that trained, assigned
or rebalanced an index are gone, and a page is a keyset walk, never an ``OFFSET``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.core.exceptions import RequestRejectedError
from src.db.repos import core_cluster_reads as reads
from src.routers.core_binding import bind_core
from src.services import core_clusters, core_paging


@pytest.fixture
def client() -> Iterator[TestClient]:
    from src.main import app

    async def no_session() -> None:
        return None

    app.dependency_overrides[bind_core] = lambda: None
    app.dependency_overrides[get_db] = no_session
    yield TestClient(app, raise_server_exceptions=False)
    for dep in (bind_core, get_db):
        app.dependency_overrides.pop(dep, None)


def _run() -> reads.ServingRun:
    when = dt.datetime(2026, 11, 23, tzinfo=dt.UTC)
    return reads.ServingRun(uuid.UUID(int=1), 9, when, when, False)


def test_the_train_assign_rebalance_and_albums_routes_are_gone(client: TestClient) -> None:
    for verb, path in (
        ('post', '/clusters/train/vehicles'),
        ('post', '/clusters/assign/vehicles'),
        ('post', '/clusters/rebalance/vehicles'),
        ('get', '/clusters/albums'),
    ):
        assert getattr(client, verb)(path).status_code in (404, 405), path
    from src.main import app

    paths = app.openapi()['paths']
    gone = ('train', 'assign', 'rebalance', 'albums')
    assert not [
        p
        for p in paths
        if p.endswith('/clusters/albums') or any(f'/clusters/{g}/' in p for g in gone)
    ]


@pytest.mark.parametrize('index', ['global', 'faces', 'nope'])
def test_an_index_with_no_clustering_run_is_a_400(client: TestClient, index: str) -> None:
    assert client.get(f'/clusters/stats/{index}').status_code == 400
    assert client.get(f'/clusters/balance/{index}').status_code == 400
    assert client.get(f'/clusters/{index}/0').status_code == 400


def test_stats_describe_the_serving_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stats(_session: object, _index: str) -> core_clusters.ClusterStats:
        return core_clusters.ClusterStats(_run(), [(4, 30), (1, 10), (7, 5)], 45, 3)

    monkeypatch.setattr(core_clusters, 'cluster_stats', stats)
    body = client.get('/clusters/stats/vehicles').json()
    assert body['status'] == 'success'
    assert body['faiss'] == {
        'is_trained': True,
        'n_clusters': 3,
        'n_vectors': 45,
        'avg_cluster_size': 15.0,
        'min_cluster_size': 5,
        'max_cluster_size': 30,
        'empty_clusters': 0,
        'trained_at': '2026-11-23T00:00:00+00:00',
    }
    assert body['opensearch_clusters'][0] == {'cluster_id': 4, 'count': 30}
    assert body['total_clusters_in_opensearch'] == 3


def test_no_run_is_an_error_status_not_a_made_up_number(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(_session: object, _index: str) -> None:
        return None

    monkeypatch.setattr(core_clusters, 'cluster_stats', none)
    stats = client.get('/clusters/stats/people').json()
    balance = client.get('/clusters/balance/people').json()
    assert (stats['status'], stats['faiss'], stats['opensearch_clusters']) == ('error', None, [])
    assert (balance['status'], balance['needs_rebalance']) == ('error', False)


def test_balance_advises_a_run_for_an_uneven_or_stale_run() -> None:
    even = core_clusters.ClusterStats(_run(), [(1, 12), (2, 10)], 22, 2)
    uneven = core_clusters.ClusterStats(_run(), [(1, 200), (2, 10)], 210, 0)
    stale = core_clusters.ClusterStats(_run(), [(1, 12), (2, 10)], 22, 30)
    assert not core_clusters.balance_of(even).needs_rebalance
    assert 'High imbalance' in str(core_clusters.balance_of(uneven).reason)
    assert 'outside the run' in str(core_clusters.balance_of(stale).reason)


def test_a_page_deeper_than_the_cap_is_a_400(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    resp = client.get('/clusters/vehicles/0', params={'page': 101, 'size': 100})
    assert resp.status_code == 400


def test_the_walk_reads_page_n_by_keys_after_the_last_row_of_the_one_before() -> None:
    rows = list(range(100))
    asked: list[tuple[int | None, int]] = []

    async def fetch(after: int | None, limit: int) -> list[int]:
        asked.append((after, limit))
        start = 0 if after is None else after + 1
        return rows[start : start + limit]

    page = asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=3, size=10))
    assert page == list(range(30, 40))
    assert asked == [(None, 30), (29, 10)]


def test_the_walk_chunks_a_deep_page_and_an_end_of_list_is_empty() -> None:
    asked: list[int] = []

    async def fetch(after: int | None, limit: int) -> list[int]:
        asked.append(limit)
        start = 0 if after is None else after + 1
        return list(range(start, min(start + limit, 5000)))

    deep = asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=9, size=100))
    assert deep == list(range(900, 1000))
    assert asked == [900, 100]
    asked.clear()
    past = asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=60, size=100))
    assert past == []
    assert max(asked) == core_paging.WALK_CHUNK


def test_a_walk_beyond_the_depth_cap_is_refused_before_any_read() -> None:
    async def fetch(_after: None, _limit: int) -> list[int]:
        raise AssertionError('no read')

    with pytest.raises(RequestRejectedError):
        asyncio.run(core_paging.keyset_page(fetch, lambda r: r, page=101, size=100))
