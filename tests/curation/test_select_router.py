"""Tests for the diversity/core-set selection overlay:
``GET /curation/crops?order=diverse``'s helper
(``diverse_order.compute_diverse_order``) and ``POST /curation/select/diverse`` +
its ``status``/``cancel`` lifecycle.

Mirrors ``test_scores_router.py``'s conventions: mount the real
curation router with OpenSearch stubbed via ``AsyncMock``, monkeypatch the
background job runner wholesale to control the async lifecycle
deterministically instead of racing a real ``asyncio.create_task``
against synchronous ``TestClient`` calls.

The three ``GET /curation/crops?order=diverse`` full-router-integration
tests below (``test_get_crops_order_diverse_*``) exercise
``src/routers/curation/crops_list.py``'s ``GET /crops`` endpoint, which
``compute_diverse_order`` plugs into. The ``compute_diverse_order``
helper itself is fully covered above by the unit-level tests that call
it directly without a router.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.services.curation.selection.pool_fetch import PoolRead
from tests.curation.vector_os_fake import docvalue_hit, no_point_in_time


class _Client(TestClient):
    """The test client with the fakes its fixture hangs on it."""

    fake_os: Any
    pool: Any


if TYPE_CHECKING:
    from collections.abc import Iterator


def _fake_scroll_client(ids_and_embeddings: list[tuple[str, list[float]]]) -> AsyncMock:
    """A minimal OpenSearch stand-in for ``fetch_pool_embeddings``'s
    scroll loop: one ``search`` call returns every hit (small test pools
    never exceed the real 2000-doc scroll page), one ``scroll`` call ends
    the scroll with an empty page, ``clear_scroll`` is a no-op."""
    fake_os = AsyncMock()
    hits = [docvalue_hit(cid, emb) for cid, emb in ids_and_embeddings]
    fake_os.create_pit = no_point_in_time()
    fake_os.search = AsyncMock(return_value={'_scroll_id': 'sid-1', 'hits': {'hits': hits}})
    fake_os.scroll = AsyncMock(return_value={'_scroll_id': 'sid-1', 'hits': {'hits': []}})
    fake_os.clear_scroll = AsyncMock(return_value=None)
    fake_os.count = AsyncMock(return_value={'count': len(ids_and_embeddings)})
    return fake_os


@pytest.fixture(autouse=True)
def _clear_diverse_order_cache() -> Iterator[None]:
    """compute_diverse_order caches by (index, query) with a TTL, keyed
    off ``current_count`` for invalidation — production always supplies
    ``current_count`` (the crops router passes the live total), but these
    tests often reuse the same trivial query across differently-mocked
    OpenSearch clients without it, so clear the module-level cache
    between tests to avoid one test's result leaking into the next."""
    from src.services.curation import diverse_order as select_mod

    select_mod._ORDER_CACHE.clear()
    yield
    select_mod._ORDER_CACHE.clear()


def _orthonormal_pool(n: int, d: int = 8) -> list[tuple[str, list[float]]]:
    """n distinct, mutually-orthonormal (as close as possible for n>d,
    falls back to repeats past d) embeddings so k-center-greedy has real
    structure to select over."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(n, d)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    return [(f'crop-{i}', base[i].tolist()) for i in range(n)]


# =============================================================================
# pool_scope: the request's scope as one item filter over the record
# =============================================================================


def test_the_scope_never_holds_the_test_holdout() -> None:
    from src.services.curation.selection.scope import pool_scope

    scope = pool_scope(item_filter=None, review_tab=None, cluster_uid=None)
    assert 'NOT s.holdout' in scope.extra


def test_the_scope_hides_set_aside_items_unless_the_filter_asks_for_them() -> None:
    from src.domain.item_filter import ItemFilter
    from src.services.curation.selection.scope import pool_scope

    plain = pool_scope(item_filter=ItemFilter(), review_tab=None, cluster_uid=None)
    asked = pool_scope(
        item_filter=ItemFilter(review_status=['excluded']), review_tab=None, cluster_uid=None
    )
    assert 'NOT s.excluded' in plain.extra
    assert 'NOT s.excluded' not in asked.extra


def test_the_cluster_and_the_tab_become_fields_of_the_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.item_filter import ItemFilter
    from src.services.curation.selection import scope as scope_module

    monkeypatch.setattr(scope_module, 'refuse_pending', lambda _f: None)
    uid = uuid.uuid4()
    merged = scope_module.pool_scope(
        item_filter=ItemFilter(class_names=['car']), review_tab='outliers', cluster_uid=uid
    ).item_filter
    assert (merged.class_names, merged.review_tab, merged.cluster_uids) == (
        ['car'],
        'outliers',
        [uid],
    )


def test_a_tab_that_contradicts_the_filters_own_is_refused() -> None:
    from src.domain.item_filter import ItemFilter
    from src.services.curation.selection.scope import pool_scope

    with pytest.raises(ValueError, match='contradicts'):
        pool_scope(
            item_filter=ItemFilter(review_tab='outliers'), review_tab='low_conf', cluster_uid=None
        )


def test_a_family_that_has_not_moved_to_the_record_refuses_the_scope() -> None:
    from src.db.queries.item_filter import FilterNotMovedError
    from src.domain.item_filter import ItemFilter
    from src.services.curation.selection.scope import pool_scope

    unmoved = ItemFilter(viz_box=(0.0, 0.0, 1.0, 1.0))
    with pytest.raises(FilterNotMovedError):
        pool_scope(item_filter=unmoved, review_tab=None, cluster_uid=None)


def test_a_stored_scope_rebuilds_the_same_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.services.curation.selection import scope as scope_module

    monkeypatch.setattr(scope_module, 'refuse_pending', lambda _f: None)
    uid = uuid.uuid4()
    request = _request_scope(uid)
    stored = request.model_dump(mode='json')
    rebuilt = scope_module.pool_scope_of(stored)
    direct = scope_module.pool_scope(
        item_filter=request.item_filter, review_tab=request.review_tab, cluster_uid=uid
    )
    assert rebuilt == direct


def _request_scope(uid: uuid.UUID) -> Any:
    from src.domain.item_filter import ItemFilter
    from src.routers.curation.select import SelectDiverseScope

    return SelectDiverseScope(
        cluster_uid=uid, review_tab='outliers', item_filter=ItemFilter(class_names=['car'])
    )


# =============================================================================
# compute_diverse_order — GET /curation/crops?order=diverse's helper
# =============================================================================


@pytest.mark.asyncio
async def test_compute_diverse_order_disabled_returns_none_without_any_os_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.diverse_order import compute_diverse_order

    monkeypatch.delenv('OP_SELECT_DIVERSE_ENABLED', raising=False)
    fake_os = _fake_scroll_client(_orthonormal_pool(5))
    result = await compute_diverse_order(
        fake_os, 'op_prj_default__items', {'match_all': {}}, embedding_field='pe_embedding'
    )
    assert result is None
    fake_os.search.assert_not_called()


@pytest.mark.asyncio
async def test_compute_diverse_order_returns_full_ranking_when_enabled_and_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.diverse_order import compute_diverse_order

    monkeypatch.setenv('OP_SELECT_DIVERSE_ENABLED', '1')
    pool = _orthonormal_pool(6)
    fake_os = _fake_scroll_client(pool)
    result = await compute_diverse_order(
        fake_os, 'op_prj_default__items', {'match_all': {}}, embedding_field='pe_embedding'
    )
    assert result is not None
    assert set(result) == {cid for cid, _ in pool}
    assert len(result) == 6


@pytest.mark.asyncio
async def test_compute_diverse_order_falls_back_above_inline_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mirrors compute_outlier_order's 'too large -> None -> caller falls
    back to default sort' contract, just with the stricter (sqrt-of-ops-
    budget) inline cap this module documents for the O(n^2*d) full-pool
    ranking case."""
    from src.services.curation.diverse_order import compute_diverse_order

    monkeypatch.setenv('OP_SELECT_DIVERSE_ENABLED', '1')
    # sync_max_ops=4 -> isqrt(4) == 2 -> inline cap is 2 rows; our pool of
    # 5 trips truncation immediately on the first (only) scroll page.
    monkeypatch.setenv('OP_SELECT_SYNC_MAX_OPS', '4')
    fake_os = _fake_scroll_client(_orthonormal_pool(5))
    result = await compute_diverse_order(
        fake_os, 'op_prj_default__items', {'match_all': {}}, embedding_field='pe_embedding'
    )
    assert result is None


@pytest.mark.asyncio
async def test_compute_diverse_order_empty_pool_returns_empty_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.diverse_order import compute_diverse_order

    monkeypatch.setenv('OP_SELECT_DIVERSE_ENABLED', '1')
    fake_os = _fake_scroll_client([])
    result = await compute_diverse_order(
        fake_os, 'op_prj_default__items', {'match_all': {}}, embedding_field='pe_embedding'
    )
    assert result == []


@pytest.mark.asyncio
async def test_compute_diverse_order_cache_hits_when_k_caps_the_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache stores the pool size (len(ids)), not len(order)
    (which is capped at k) — otherwise a second call with the same
    current_count=pool_size could never hit the cache when k < pool_size,
    since len(order) < pool_size would never equal the fresh current_count."""
    from src.services.curation.diverse_order import compute_diverse_order

    monkeypatch.setenv('OP_SELECT_DIVERSE_ENABLED', '1')
    pool = _orthonormal_pool(6)
    fake_os = _fake_scroll_client(pool)

    first = await compute_diverse_order(
        fake_os,
        'op_prj_default__items',
        {'match_all': {}},
        embedding_field='pe_embedding',
        current_count=6,
        k=2,
    )
    assert first is not None
    assert len(first) == 2
    assert fake_os.search.await_count == 1

    second = await compute_diverse_order(
        fake_os,
        'op_prj_default__items',
        {'match_all': {}},
        embedding_field='pe_embedding',
        current_count=6,
        k=2,
    )
    assert second == first
    # Still 1 -- the second call hit the cache instead of re-scrolling.
    assert fake_os.search.await_count == 1


# =============================================================================
# GET /curation/crops?order=diverse — full router integration
# =============================================================================


@pytest.fixture
def crops_app_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    fake_os = AsyncMock()
    fake_os.search = AsyncMock(
        return_value={
            'hits': {
                'total': {'value': 2},
                'hits': [
                    {'_id': 'crop-a', '_source': {'crop_id': 'crop-a', 'image_path': '/a.jpg'}},
                    {'_id': 'crop-b', '_source': {'crop_id': 'crop-b', 'image_path': '/b.jpg'}},
                ],
            }
        }
    )
    fake_os.mget = AsyncMock(
        return_value={
            'docs': [
                {
                    '_id': 'crop-b',
                    'found': True,
                    '_source': {'crop_id': 'crop-b', 'image_path': '/b.jpg'},
                },
                {
                    '_id': 'crop-a',
                    'found': True,
                    '_source': {'crop_id': 'crop-a', 'image_path': '/a.jpg'},
                },
            ]
        }
    )
    # order=diverse/outliers do a dedicated exact count of the
    # embedding-bearing pool before ranking.
    fake_os.count = AsyncMock(return_value={'count': 2})
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os

    async def no_database():
        yield None

    from src.core.db_session import get_db

    app.dependency_overrides[get_db] = no_database
    monkeypatch.setattr('src.routers.curation.crops_list.current_project_id', lambda: None)

    async def plain_page(*_a, **_k):
        from curation.crops_route_fakes import counts, record
        from src.domain.list_totals import Total
        from src.services.curation.crop_listing import CropPage

        return CropPage([record(1), record(2)], None, counts(Total.exact(2)))

    monkeypatch.setattr('src.routers.curation.crops_list.crop_page', plain_page)
    client = _Client(app)
    client.fake_os = fake_os
    return client


def test_get_crops_order_diverse_flag_off_behaves_like_default(
    crops_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_SELECT_DIVERSE_ENABLED', raising=False)
    r_default = crops_app_client.get(
        '/curation/projects/default/crops', params={'order': 'default'}
    )
    r_diverse = crops_app_client.get(
        '/curation/projects/default/crops', params={'order': 'diverse'}
    )
    assert r_default.status_code == r_diverse.status_code == 200
    assert r_default.json() == r_diverse.json()


def test_get_crops_order_diverse_uses_the_computed_order_when_enabled(
    crops_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        'src.services.curation.diverse_order.compute_diverse_order',
        AsyncMock(return_value=['crop-b', 'crop-a']),
    )
    # what the list hides is read from the record (the database tier's tests)
    hidden = {'test_holdout': 3, 'excluded': 1, 'capped': False}
    monkeypatch.setattr(
        'src.routers.curation.crops_list.hidden_wire', AsyncMock(return_value=hidden)
    )
    r = crops_app_client.get(
        '/curation/projects/default/crops', params={'order': 'diverse', 'page_size': 50}
    )
    assert r.status_code == 200
    body = r.json()
    assert body['hidden'] == hidden
    assert body['total'] == 2
    assert [c['crop_id'] for c in body['crops']] == ['crop-b', 'crop-a']


def test_get_crops_order_diverse_falls_back_when_helper_returns_none(
    crops_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        'src.services.curation.diverse_order.compute_diverse_order',
        AsyncMock(return_value=None),
    )
    r_default = crops_app_client.get(
        '/curation/projects/default/crops', params={'order': 'default'}
    )
    r_diverse = crops_app_client.get(
        '/curation/projects/default/crops', params={'order': 'diverse'}
    )
    assert r_diverse.json() == r_default.json()


# =============================================================================
# POST /curation/select/diverse + status/cancel
# =============================================================================


class _FakePool:
    """The record's side of the selection: how many items the scope keeps and the pool it reads."""

    def __init__(self) -> None:
        self.count = 0
        self.read = PoolRead([], np.zeros((0, 0), dtype=np.float32), False)
        self.open_error: Exception | None = None
        self.scopes: list[Any] = []
        self.caps: list[int] = []


@pytest.fixture
def select_app_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    pool = _FakePool()

    async def open_pool(_session, _project, scope):
        if pool.open_error is not None:
            raise pool.open_error
        pool.scopes.append(scope)
        return 'query'

    async def pool_count(_session, _project, _query, *, cap):
        pool.caps.append(cap)
        return pool.count

    async def fetch_pool(_session, _project, _query, *, cap):
        return pool.read

    @asynccontextmanager
    async def project_tx(_session, _project):
        yield None

    monkeypatch.setattr('src.routers.curation.select.open_pool', open_pool)
    monkeypatch.setattr('src.routers.curation.select.pool_count', pool_count)
    monkeypatch.setattr('src.routers.curation.select.fetch_pool', fetch_pool)
    monkeypatch.setattr('src.routers.curation.select.project_tx', project_tx)
    monkeypatch.setattr('src.routers.curation.select.current_project_id', lambda: 'project-id')
    monkeypatch.setenv('OP_SELECT_DIVERSE_ENABLED', '1')
    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    fake_os = AsyncMock()
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os

    async def no_database():
        yield None

    app.dependency_overrides[get_db] = no_database
    client = _Client(app)
    client.fake_os = fake_os
    client.pool = pool
    return client


def _job_seam(monkeypatch: pytest.MonkeyPatch, latest) -> AsyncMock:
    start = AsyncMock()
    monkeypatch.setattr('src.services.curation.selection.job.start', start)
    monkeypatch.setattr(
        'src.services.curation.latest_job.latest_job', AsyncMock(return_value=latest)
    )
    return start


def test_select_diverse_disabled_400(
    select_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_SELECT_DIVERSE_ENABLED', raising=False)
    r = select_app_client.post('/curation/projects/default/select/diverse', json={'k': 5})
    assert r.status_code == 400
    assert 'disabled' in r.json()['detail']


def test_select_diverse_unmoved_filter_family_400(select_app_client: _Client) -> None:
    """A tab or a cluster is a filter family that reads the record only once it has moved there:
    until then the scope is refused, never answered without the predicate."""
    r = select_app_client.post(
        '/curation/projects/default/select/diverse',
        json={'k': 5, 'scope': {'item_filter': {'viz_box': [0.0, 0.0, 1.0, 1.0]}}},
    )
    assert r.status_code == 400
    assert 'viz_box' in r.json()['detail']


def test_select_diverse_sync_path_respects_k_and_stays_in_scope(
    select_app_client: _Client,
) -> None:
    pool = _orthonormal_pool(6)
    ids = [cid for cid, _ in pool]
    select_app_client.pool.count = 6
    select_app_client.pool.read = PoolRead(
        ids, np.array([emb for _, emb in pool], dtype=np.float32), False
    )

    r = select_app_client.post('/curation/projects/default/select/diverse', json={'k': 3})
    assert r.status_code == 200
    body = r.json()
    assert body['method'] == 'kcenter_greedy'
    assert body['version'] == 'v1'
    assert body['n_pool'] == 6
    assert len(body['crop_ids']) == 3
    assert set(body['crop_ids']) <= set(ids)


def test_select_diverse_scope_takes_the_workspace_item_filter(
    select_app_client: _Client,
) -> None:
    r = select_app_client.post(
        '/curation/projects/default/select/diverse',
        json={'k': 3, 'scope': {'item_filter': {'class_names': ['car']}}},
    )
    assert r.status_code == 200
    assert r.json()['n_pool'] == 0
    [scope] = select_app_client.pool.scopes
    assert scope.item_filter.class_names == ['car']
    assert 'NOT s.holdout' in scope.extra


def test_select_diverse_refuses_a_bad_item_filter(select_app_client: _Client) -> None:
    """The filter SQL refuses a malformed band (a ``ValueError``): the route answers 400."""
    select_app_client.pool.open_error = ValueError('conf_min is above conf_max')
    r = select_app_client.post(
        '/curation/projects/default/select/diverse',
        json={'k': 3, 'scope': {'item_filter': {'conf_min': 0.9, 'conf_max': 0.1}}},
    )
    assert r.status_code == 400
    assert 'conf_min' in r.json()['detail']


def test_select_diverse_without_a_primary_space_is_409(select_app_client: _Client) -> None:
    from src.services.curation.selection.pool_fetch import PoolSpaceError

    select_app_client.pool.open_error = PoolSpaceError('no primary item space')
    r = select_app_client.post('/curation/projects/default/select/diverse', json={'k': 3})
    assert r.status_code == 409


def test_select_diverse_counts_one_past_the_fetch_cap(select_app_client: _Client) -> None:
    from src.services.curation.diverse_order import max_n

    select_app_client.post('/curation/projects/default/select/diverse', json={'k': 3})
    assert select_app_client.pool.caps == [max_n() + 1]


def test_select_diverse_job_path_for_large_pool(
    select_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tiny OP_SELECT_SYNC_MAX_OPS forces the job path: the route queues the job and answers
    202 with its state (the queue, busy and run paths are in ``tests/curation/jobs_a``)."""
    monkeypatch.setenv('OP_SELECT_SYNC_MAX_OPS', '1')
    select_app_client.pool.count = 50_000
    queued = SimpleNamespace(
        id='j1',
        status='queued',
        started_at=None,
        finished_at=None,
        error_message=None,
        params={'k': 1000, 'scope': {}},
        progress={},
        result=None,
    )
    start = _job_seam(monkeypatch, queued)

    r = select_app_client.post('/curation/projects/default/select/diverse', json={'k': 1000})

    assert r.status_code == 202
    assert (r.json()['status'], r.json()['k']) == ('queued', 1000)
    assert start.await_args is not None
    assert start.await_args.kwargs['k'] == 1000
    assert set(start.await_args.kwargs) == {'k', 'seed_crop_id', 'scope', 'max_n'}


def test_select_status_idle_with_no_job(
    select_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_seam(monkeypatch, None)
    r = select_app_client.get('/curation/projects/default/select/status')
    assert r.status_code == 200
    assert r.json()['status'] == 'idle'


def test_select_cancel_with_no_job_running(
    select_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_seam(monkeypatch, None)
    monkeypatch.setattr(
        'src.services.curation.latest_job.cancel_latest', AsyncMock(return_value=False)
    )
    r = select_app_client.post('/curation/projects/default/select/cancel')
    assert r.status_code == 200
    assert r.json()['cancelled'] is False


def _stored(ids: list[str], status: str = 'completed') -> AsyncMock:
    return AsyncMock(return_value=(status, {'crop_ids': ids, 'n_pool': 9}))


def _items_url(job_id: str = '00000000-0000-0000-0000-000000000001') -> str:
    return f'/curation/projects/default/select/diverse/{job_id}/items'


def test_select_items_pages_the_stored_result_in_order(
    select_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [str(uuid.uuid4()) for _ in range(5)]
    monkeypatch.setattr('src.routers.curation.select.stored_selection', _stored(ids))

    async def by_ids(_session: Any, _project: Any, wanted: list[Any]) -> list[str]:
        return [str(w) for w in wanted]

    monkeypatch.setattr('src.routers.curation.select.crop_records_by_wire_ids', by_ids)
    monkeypatch.setattr(
        'src.routers.curation.select.serialize_records', lambda rs: [{'crop_id': r} for r in rs]
    )

    first = select_app_client.get(_items_url(), params={'limit': 2}).json()
    second = select_app_client.get(
        _items_url(), params={'limit': 2, 'cursor': first['next_cursor']}
    ).json()
    last = select_app_client.get(
        _items_url(), params={'limit': 2, 'cursor': second['next_cursor']}
    ).json()

    pages = [[c['crop_id'] for c in p['crops']] for p in (first, second, last)]
    assert pages == [ids[0:2], ids[2:4], ids[4:]]
    assert [p['total'] for p in (first, second, last)] == [5, 5, 5]
    assert last['next_cursor'] is None
    assert len({c for page in pages for c in page}) == 5


def test_select_status_serves_the_count_not_the_id_list() -> None:
    from src.services.curation.selection.job import state_dict

    view = SimpleNamespace(
        id='j1',
        status='completed',
        started_at=None,
        finished_at=None,
        error_message=None,
        params={'k': 2, 'scope': {}},
        progress={'total': 9},
        result={'selection': {'crop_ids': ['a', 'b'], 'method': 'kcenter_greedy', 'n_pool': 9}},
    )
    assert state_dict(view)['result'] == {  # type: ignore[arg-type]
        'method': 'kcenter_greedy',
        'n_pool': 9,
        'n_selected': 2,
    }


def test_select_items_refuses_a_cursor_of_another_sort(
    select_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation.list_cursor import encode_cursor

    monkeypatch.setattr('src.routers.curation.select.stored_selection', _stored(['a']))
    r = select_app_client.get(_items_url(), params={'cursor': encode_cursor('other', [1])})
    assert r.status_code == 400


def test_select_items_waits_for_a_finished_job(
    select_app_client: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('src.routers.curation.select.stored_selection', _stored([], 'running'))
    assert select_app_client.get(_items_url()).status_code == 409


# =============================================================================
# Regression guard — the selection overlay never writes cluster fields or
# mutates OpenSearch at all (hard constraint: "100% read-only selection").
# Equivalent in spirit to
# test_crop_scores.py::test_no_scorer_writes_cluster_fields, but this
# overlay isn't a CropScorer (it has no `writes` ClassVar to parametrize
# over — it writes NOTHING), so the guard here is structural: scan the
# actual source for any OpenSearch mutation call or forbidden field-name
# write, across every module this Phase 4 change added.
# =============================================================================


_FORBIDDEN_CLUSTER_FIELDS = ('cluster_id', 'cluster_subid', 'cluster_distance')
_SELECTION_SOURCE_FILES = (
    'src/services/curation/selection/__init__.py',
    'src/services/curation/selection/kcenter_greedy.py',
    'src/services/curation/selection/pool_fetch.py',
    'src/services/curation/selection/scope.py',
    'src/services/curation/selection/job.py',
    'src/services/curation/diverse_order.py',
    'src/routers/curation/select.py',
)


def test_selection_overlay_never_mutates_opensearch() -> None:
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    write_call_pattern = re.compile(r'\.(bulk|update|index)\s*\(')
    for rel_path in _SELECTION_SOURCE_FILES:
        src = (repo_root / rel_path).read_text()
        for match in write_call_pattern.finditer(src):
            # '.index(' is also the plain list/str method (e.g.
            # `ids.index(seed_crop_id)`) — only flag it when it looks like
            # an OpenSearch client call (`client.index(` / `opensearch.index(`).
            if match.group(1) == 'index':
                prefix = src[max(0, match.start() - 20) : match.start()]
                if not re.search(r'(opensearch|client|os)\s*$', prefix):
                    continue
            raise AssertionError(
                f'{rel_path} appears to call an OpenSearch write method '
                f'({match.group(0)!r}) -- the selection overlay must stay 100% read-only'
            )


def test_the_pool_statement_only_reads_the_record() -> None:
    """The selection reads its pool with one ``COPY ... TO STDOUT`` over a ``SELECT``: a statement
    that cannot write, and it names none of the cluster fields the selection must never change."""
    from src.db.repos.vector_stream import item_stream_sql

    sql = item_stream_sql('vec.v7_i_pe_item_v1', where='NOT s.holdout', limit=True)
    assert sql.startswith('COPY (SELECT ')
    assert sql.endswith('TO STDOUT (FORMAT BINARY)')
    assert not {'INSERT', 'UPDATE', 'DELETE'} & set(sql.upper().split())
    assert not [f for f in _FORBIDDEN_CLUSTER_FIELDS if f in sql]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
