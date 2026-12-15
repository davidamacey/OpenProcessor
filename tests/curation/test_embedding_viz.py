"""Tests for the visualization-only UMAP projection overlay.

Never fits a real UMAP here — ``fit_projection`` (the only
function in ``embedding_viz.py`` that imports ``umap``) is monkeypatched
wholesale in every test that exercises the job lifecycle, the same
convention ``test_scores_router.py``'s ``run_scoring_job`` monkeypatch
uses for its own job entrypoint.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any, cast

import numpy as np
import pytest
from config_store.memory_settings import current

from curation import viz_read_fakes
from src.domain.item_filter import ItemFilter
from src.services.curation import embedding_viz_read
from tests._fake_args import fake_session


# =============================================================================
# Own state slot — never the retired clustering reducer's names
# =============================================================================


def test_viz_reducer_slot_is_distinct_from_the_clustering_reducers() -> None:
    from src.services.curation import embedding_viz
    from src.services.curation.clustering import umap_state

    assert embedding_viz.VIZ_REDUCER_STATE_ID not in {
        umap_state.state_id_for('gpu'),
        umap_state.state_id_for('cpu'),
    }


# =============================================================================
# _subsample — deterministic downsample
# =============================================================================


def test_subsample_noop_when_pool_fits() -> None:
    from src.services.curation.embedding_viz import _subsample

    ids = [f'c{i}' for i in range(5)]
    emb = np.arange(5 * 4, dtype=np.float32).reshape(5, 4)
    out_ids, out_emb = _subsample(ids, emb, max_n=10)
    assert out_ids == ids
    assert np.array_equal(out_emb, emb)


def test_subsample_deterministic_and_capped() -> None:
    from src.services.curation.embedding_viz import _subsample

    ids = [f'c{i}' for i in range(1000)]
    emb = np.arange(1000 * 4, dtype=np.float32).reshape(1000, 4)
    ids_a, emb_a = _subsample(ids, emb, max_n=50, seed=7)
    ids_b, emb_b = _subsample(ids, emb, max_n=50, seed=7)
    assert ids_a == ids_b
    assert np.array_equal(emb_a, emb_b)
    assert len(ids_a) == 50
    assert set(ids_a) <= set(ids)


# =============================================================================
# run_projection_job — full run over a synthetic pool, fit mocked (the queue, busy and scope
# validation of the start are in tests/curation/jobs_a)
# =============================================================================

PROJECT = uuid.UUID(int=9)


class _Ctx:
    """The surface of ``JobContext`` the job uses, with a session that is only a marker."""

    def __init__(self, **params: Any) -> None:
        self.project_id = PROJECT
        self.params = {'scope': 'residual', 'cluster_uid': None, 'max_n': 100} | params
        self.progresses: list[tuple[Any, ...]] = []
        self.cancel = False

    def cancelled(self) -> bool:
        return self.cancel

    async def progress(self, *args: Any, **_: Any) -> None:
        self.progresses.append(args)

    @asynccontextmanager
    async def session(self):
        yield object()


class _Record:
    """The writes the projection makes: the analyser and the ``item_projections`` upserts."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rows: list[dict[str, Any]] = []
        self.tables: set[str] = set()
        self.analysers: list[dict[str, Any]] = []

        async def keys(_session: Any, _project: Any, ids: Any) -> dict[str, int]:
            return {i: n for n, i in enumerate(ids)}

        async def upsert(_session: Any, _project: Any, writes: Any) -> int:
            for write in writes:
                self.tables.add(write.table)
                self.rows.extend(write.rows)
            return 0

        async def analyser(_session: Any, **kw: Any) -> int:
            self.analysers.append(kw)
            return 21

        monkeypatch.setattr('src.db.repos.items.item_keys_by_crop_id', keys)
        monkeypatch.setattr('src.db.repos.results.upsert_results', upsert)
        monkeypatch.setattr('src.db.repos.analysers.get_or_create_analyser', analyser)


def _fake_residual_fetch(ids_and_embeddings: list[tuple[str, list[float]]]):
    ids = [cid for cid, _ in ids_and_embeddings]
    emb = np.asarray([e for _, e in ids_and_embeddings], dtype=np.float32)

    async def _fake(
        _session: Any, _project: Any, *, exclude_holdout: bool
    ) -> tuple[list[str], np.ndarray]:
        assert exclude_holdout
        return ids, emb

    return _fake


@pytest.mark.asyncio
async def test_run_projection_job_writes_only_projection_rows_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import embedding_viz

    pool = [(f'crop-{i}', [float(i), float(i + 1)]) for i in range(6)]
    monkeypatch.setattr(
        'src.services.curation.clustering.residual_fetch.fetch_residual_embeddings',
        _fake_residual_fetch(pool),
    )
    fake_xy = np.arange(len(pool) * 2, dtype=np.float32).reshape(len(pool), 2)

    async def _fake_fit(embeddings):
        return fake_xy, '2026-09-11T00:00:00+00:00'

    monkeypatch.setattr(embedding_viz, 'fit_projection', _fake_fit)
    record = _Record(monkeypatch)

    result = await embedding_viz.run_projection_job(cast('Any', _Ctx()))

    assert result['n_written'] == len(pool)
    assert result['projection_version'] == embedding_viz.VIZ_PROJECTION_VERSION
    saved = current().projection
    assert saved is not None
    assert saved['projection_version'] == embedding_viz.VIZ_PROJECTION_VERSION
    assert saved['n_points'] == len(pool)
    # one analyser, one table, every item once, and nothing of a cluster placement
    assert record.tables == {'item_projections'}
    assert {r['analyser_id'] for r in record.rows} == {21}
    assert record.analysers[0]['kind'] == 'projection'
    assert [[r['x'], r['y']] for r in record.rows] == fake_xy.tolist()
    assert all(set(r) == {'item_key', 'analyser_id', 'x', 'y'} for r in record.rows)


@pytest.mark.asyncio
async def test_run_projection_job_empty_pool_completes_with_zero_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import embedding_viz

    monkeypatch.setattr(
        'src.services.curation.clustering.residual_fetch.fetch_residual_embeddings',
        _fake_residual_fetch([]),
    )

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError('fit_projection must not be called for an empty pool')

    monkeypatch.setattr(embedding_viz, 'fit_projection', _boom)
    record = _Record(monkeypatch)

    assert await embedding_viz.run_projection_job(cast('Any', _Ctx())) == {'n_written': 0}
    assert record.rows == []


# =============================================================================
# The cluster scope reads the cluster's members through the record pool
# =============================================================================


class _Pool:
    """Stands in for ``open_pool`` / ``fetch_pool``: a pool of ``size`` items that is ``truncated``
    for any cap below it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, size: int) -> None:
        self.size = size
        self.scopes: list[Any] = []
        self.caps: list[int] = []

        async def open_pool(_session: Any, _project: Any, scope: Any) -> object:
            self.scopes.append(scope)
            return object()

        async def fetch_pool(_session: Any, _project: Any, _query: Any, *, cap: int) -> Any:
            from src.services.curation.selection.pool_fetch import PoolRead

            self.caps.append(cap)
            if self.size > cap:
                return PoolRead([], np.zeros((0, 0), dtype=np.float32), True)
            ids = [uuid.UUID(int=i + 1).hex for i in range(self.size)]
            return PoolRead(ids, np.ones((self.size, 3), dtype=np.float32), False)

        monkeypatch.setattr('src.services.curation.selection.pool_fetch.open_pool', open_pool)
        monkeypatch.setattr('src.services.curation.selection.pool_fetch.fetch_pool', fetch_pool)


@pytest.mark.asyncio
async def test_the_cluster_scope_reads_the_members_of_that_cluster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import embedding_viz

    pool = _Pool(monkeypatch, 4)
    uid = uuid.uuid4()

    ids, matrix = await embedding_viz._fetch_pool(
        _Ctx().session, PROJECT, scope='cluster', cluster_uid=uid, max_n=10
    )

    (scope,) = pool.scopes
    assert scope.item_filter.cluster_uids == [uid]
    assert scope.item_filter.review_tab is None
    assert pool.caps == [10]
    assert ids == [uuid.UUID(int=i + 1).hex for i in range(4)]  # the wire form of the ids
    assert matrix.shape == (4, 3)


@pytest.mark.asyncio
async def test_a_cluster_over_the_cap_is_read_again_wider_and_sampled_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import embedding_viz

    pool = _Pool(monkeypatch, 50)

    ids, matrix = await embedding_viz._fetch_pool(
        _Ctx().session, PROJECT, scope='cluster', cluster_uid=uuid.uuid4(), max_n=20
    )

    assert pool.caps == [20, 200]
    assert len(ids) == 20
    assert matrix.shape == (20, 3)


@pytest.mark.asyncio
async def test_a_cluster_beyond_ten_times_the_cap_fails_instead_of_drawing_part_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import embedding_viz

    _Pool(monkeypatch, 500)

    with pytest.raises(ValueError, match='more than 100'):
        await embedding_viz._fetch_pool(
            _Ctx().session, PROJECT, scope='cluster', cluster_uid=uuid.uuid4(), max_n=10
        )


@pytest.mark.asyncio
async def test_a_project_with_no_primary_space_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import embedding_viz
    from src.services.curation.selection.pool_fetch import PoolSpaceError

    async def no_space(*_args: Any, **_kw: Any) -> None:
        raise PoolSpaceError('the project has no primary item embedding space to select from')

    monkeypatch.setattr('src.services.curation.selection.pool_fetch.open_pool', no_space)

    with pytest.raises(PoolSpaceError):
        await embedding_viz._fetch_pool(
            _Ctx().session, PROJECT, scope='cluster', cluster_uid=uuid.uuid4(), max_n=10
        )


# =============================================================================
# get_cached_projection — the GET-only read path. MUST NEVER trigger a fit.
# =============================================================================


@pytest.mark.asyncio
async def test_get_cached_projection_not_built_when_no_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = viz_read_fakes.Reads(monkeypatch)
    current().projection = None

    with pytest.raises(embedding_viz_read.ProjectionNotBuiltError):
        await embedding_viz_read.get_cached_projection(
            fake_session(object()), PROJECT, ItemFilter()
        )
    assert reads.limits == []


@pytest.mark.asyncio
async def test_get_cached_projection_never_triggers_a_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The load-bearing assertion: the GET read path is genuinely unreachable from the fit
    function. Monkeypatch `fit_projection` to explode if ever called, then drive the full GET path
    with a metadata row present and confirm no exception."""
    from src.services.curation import embedding_viz

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError('get_cached_projection must never call fit_projection')

    monkeypatch.setattr(embedding_viz, 'fit_projection', _boom)
    monkeypatch.setattr(embedding_viz, '_build_reducer', _boom)
    viz_read_fakes.Reads(monkeypatch, [viz_read_fakes.point('crop-a')], items=1)
    current().projection = {
        'projection_version': 'umap_viz_v1',
        'fitted_at': '2026-09-11T00:00:00+00:00',
        'scope': 'residual',
        'cluster_uid': None,
        'n_points': 1,
    }

    result = await embedding_viz_read.get_cached_projection(
        fake_session(object()),
        PROJECT,
        ItemFilter(),
        max_points=10,
    )

    assert result['projection_version'] == 'umap_viz_v1'
    assert result['fitted_at'] == '2026-09-11T00:00:00+00:00'
    assert result['stale'] is False
    assert result['points'] == [
        {
            'crop_id': 'crop-a',
            'x': 1.0,
            'y': 2.0,
            'cluster_uid': '6f1c1d3e-0a7e-4c55-9d5e-2f0f8f2a9b11',
            'class_name': None,
            'class_source': 'vlm_unmatched',
            'matched': True,
            'colour_index': 0,
            'thumbnail_url': '/curation/projects/default/crops/crop-a/thumbnail?v=7&c=aaaaaaaaaaaa',
        }
    ]


@pytest.mark.asyncio
async def test_get_cached_projection_is_stale_when_items_outside_the_holdout_exceed_the_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current().projection = {
        'projection_version': 'umap_viz_v1',
        'fitted_at': 't0',
        'n_points': 10,
    }
    viz_read_fakes.Reads(monkeypatch, items=14, holdout=3)  # 11 items to draw, 10 points written
    result = await embedding_viz_read.get_cached_projection(
        fake_session(object()), PROJECT, ItemFilter()
    )
    assert result['stale'] is True

    viz_read_fakes.Reads(monkeypatch, items=13, holdout=3)
    result = await embedding_viz_read.get_cached_projection(
        fake_session(object()), PROJECT, ItemFilter()
    )
    assert result['stale'] is False


@pytest.mark.asyncio
async def test_get_cached_projection_reads_at_most_max_points_and_passes_the_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared filter only decides ``matched``: it is a column of the read, never a narrowing."""
    current().projection = {'projection_version': 'umap_viz_v1', 'fitted_at': 't0', 'n_points': 0}
    reads = viz_read_fakes.Reads(monkeypatch)

    await embedding_viz_read.get_cached_projection(
        fake_session(object()),
        PROJECT,
        ItemFilter(class_id=7),
        max_points=5,
    )

    assert reads.limits == [5]
    (where,) = reads.wheres
    assert 's.class_id' in where.where
    assert where.params


@pytest.mark.asyncio
async def test_a_failed_read_is_unavailable_never_not_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import OperationalError

    current().projection = {'projection_version': 'umap_viz_v1', 'fitted_at': 't0', 'n_points': 0}
    viz_read_fakes.Reads(monkeypatch)

    async def down(*_a: Any, **_k: Any) -> Any:
        raise OperationalError('select', {}, Exception('down'))

    monkeypatch.setattr(embedding_viz_read, 'projection_points', down)

    with pytest.raises(embedding_viz_read.ProjectionUnavailableError):
        await embedding_viz_read.get_cached_projection(
            fake_session(object()), PROJECT, ItemFilter()
        )


# =============================================================================
# The viz box is asked of the projection row by its primary key
# =============================================================================


def test_a_viz_box_is_a_primary_key_probe_of_the_projection_row() -> None:
    from src.db.queries.item_filter import FilterScope as Scope, item_filter_sql

    where = item_filter_sql(ItemFilter(viz_box=(0.0, -1.0, 2.5, 3.0)), Scope())

    assert 'FROM item_projections p WHERE p.item_key = s.item_key' in where.where
    assert 'p.x BETWEEN' in where.where
    assert 'p.y BETWEEN' in where.where
    assert sorted(cast('float', v) for v in where.params.values()) == [-1.0, 0.0, 2.5, 3.0]


# =============================================================================
# Regression guard — never writes a cluster placement.
# =============================================================================


def test_the_projection_writer_writes_only_the_projection_table() -> None:
    import inspect

    from src.services.curation import embedding_viz

    src = inspect.getsource(embedding_viz._write_coordinates)
    assert "ResultWrite('item_projections'" in src
    for forbidden in ('cluster_uid', 'cluster_state', 'cluster_distance', 'cluster_memberships'):
        assert forbidden not in src


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
