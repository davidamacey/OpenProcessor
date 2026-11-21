"""2-D UMAP projection for **visualization only**.

Non-negotiable design rules:

1. **Own persisted state slot.** Never touches
   ``umap_state.umap_state_joblib_path{,_cuml}()`` or the
   ``op_umap_state`` index — those belong to the *retired* clustering
   reducer (UMAP collapsed most of the residual pool into one
   mega-cluster and was retired for clustering). This module's state
   lives at ``umap_viz_state.joblib``
   (disk) and the ``op_umap_viz_state`` index — deliberately distinct
   names, never imported by/from ``embedding_reduce.py`` / ``umap_state.py`` /
   ``routers/curation/umap.py``.
2. **Never fits on a request path.** ``fit_projection`` (the only
   function importing ``umap`` / calling ``.fit_transform``) is reachable
   solely from :func:`run_projection_job`, queued only by
   :func:`start` (``POST /curation/viz/projection/rebuild``).
   ``GET /curation/viz/projection`` calls only
   :func:`get_cached_projection`, a plain read of the ``item_projections`` rows —
   enforced by
   ``tests/curation/test_embedding_viz.py::test_get_cached_projection_never_triggers_a_fit``.
3. **Color comes from the served ``cluster_uid`` of the serving partition** — this module
   doesn't invent a second cluster concept and never assigns or writes it; the read serves it
   verbatim for the consumer to color by.
4. **Only writes ``item_projections``** (one ``x``, ``y`` row per item under the projection
   analyser). Never a cluster placement.

The pool is read from the record: ``scope='residual'`` delegates to
:func:`src.services.curation.clustering.residual_fetch.fetch_residual_embeddings`
(the same pool ``item_scores.job`` uses); ``scope='cluster'`` reads the members of the cluster
through :func:`src.services.curation.selection.pool_fetch.fetch_pool` (the building block the select
router uses). Both leave the frozen test holdout out.

The job is a queued ``embedding_viz`` job (one at a time per project); a Celery worker runs
:func:`run_projection_job`. UMAP is imported inside the task, never at module import. Every
rebuild does one full fresh ``fit_transform`` and writes coordinates; persisting the fitted
reducer is for provenance only, not a functional requirement.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy.exc import SQLAlchemyError

from src.core.logging import get_logger
from src.db.repos import settings as settings_repo
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_wire
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.clustering.umap_state import reducer_stored, save_reducer
from src.services.curation.latest_job import common_state
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.db.session import OpenSession
    from src.schemas.jobs import JobView
    from src.tasks.runtime.context import JobContext


logger = get_logger(__name__)


# Run metadata is the project's ``projection_states`` row; the fitted reducer is a blob behind the
# storage seam under its own slot, never one of the clustering reducer's (umap_state.py).
VIZ_REDUCER_STATE_ID = 'viz'


# Viz-only UMAP hyperparameters. min_dist is higher than the clustering
# reducer's 0.0 (UMAP_MIN_DIST in pool_size.py) -- a viz scatter
# benefits from a bit more visual spread between points; this has zero
# effect on clustering since nothing here ever feeds the clustering.
VIZ_N_COMPONENTS = 2
VIZ_N_NEIGHBORS = 15
VIZ_MIN_DIST = 0.1
VIZ_METRIC = 'cosine'
VIZ_RANDOM_STATE = 42

# Bumped whenever the fit recipe (hyperparameters/embedding field) changes
# so a served point's provenance is unambiguous -- mirrors item_scores'
# per-scorer ``version`` stamp.
VIZ_PROJECTION_VERSION = 'umap_viz_v1'
# The integer the projection_states row stores; the items keep the string stamp above.
VIZ_PROJECTION_NUMBER = int(VIZ_PROJECTION_VERSION.rsplit('v', 1)[1])

KIND = 'embedding_viz'

# Job pool cap. Residual-scope fetch has no built-in cap (unlike
# selection.pool_fetch's `cap` kwarg), so this module samples down to
# max_n *after* the fetch, deterministically (seeded).
DEFAULT_MAX_N = 20_000


async def start(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    scope: str,
    cluster_uid: uuid.UUID | None = None,
    max_n: int = DEFAULT_MAX_N,
) -> JobRow:
    """Queue the projection fit (409 ``job_busy`` while one is active; ``ValueError`` for a bad
    ``scope``)."""
    if scope not in {'residual', 'cluster'}:
        raise ValueError(f"scope must be 'residual' or 'cluster', got {scope!r}")
    if scope == 'cluster' and cluster_uid is None:
        raise ValueError("cluster_uid is required when scope='cluster'")
    started = await start_job(
        session,
        KIND,
        project,
        params={
            'scope': scope,
            'cluster_uid': None if cluster_uid is None else str(cluster_uid),
            'max_n': max_n,
        },
        requested_by='api',
    )
    return started.job


def state_dict(view: JobView | None) -> dict[str, Any]:
    """The ``/viz/projection/status`` wire of a job row."""
    params = (view.params if view else None) or {}
    progress = (view.progress if view else None) or {}
    result = (view.result if view else None) or {}
    return {
        **common_state(view),
        'scope': params.get('scope', ''),
        'cluster_uid': params.get('cluster_uid'),
        'n_pool': int(progress.get('total') or 0),
        'n_written': int(result.get('n_written') or 0),
        'projection_version': result.get('projection_version'),
    }


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(xf, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return xf / norms


def _subsample(
    ids: list[str], embeddings: np.ndarray, max_n: int, *, seed: int = VIZ_RANDOM_STATE
) -> tuple[list[str], np.ndarray]:
    """Deterministic random downsample to ``max_n`` rows. A no-op if the
    pool already fits. Random (not "first max_n") so the sample isn't
    biased toward whatever a scroll/slice happens to return first."""
    if len(ids) <= max_n:
        return ids, embeddings
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ids), size=max_n, replace=False)
    idx.sort()
    return [ids[i] for i in idx.tolist()], embeddings[idx]


CLUSTER_POOL_FACTOR = 10
"""A cluster larger than ``max_n`` is read up to this many times ``max_n`` and sampled down."""


async def _fetch_pool(
    open_session: OpenSession,
    project: uuid.UUID,
    *,
    scope: str,
    cluster_uid: uuid.UUID | None,
    max_n: int,
) -> tuple[list[str], np.ndarray]:
    """The pool of ``scope`` as ``(wire ids, rows)``, at most ``max_n`` of them, read from the record
    (module docstring). A project with no primary item space raises ``PoolSpaceError``: a map is
    never drawn from nothing."""
    if scope == 'cluster':
        from src.services.curation.selection.pool_fetch import fetch_pool, open_pool
        from src.services.curation.selection.scope import pool_scope

        async with open_session() as session:
            query = await open_pool(
                session,
                project,
                pool_scope(item_filter=None, review_tab=None, cluster_uid=cluster_uid),
            )
            read = await fetch_pool(session, project, query, cap=max_n)
            if read.truncated:
                # a viz job may take longer than an inline request: read more and sample down
                read = await fetch_pool(session, project, query, cap=CLUSTER_POOL_FACTOR * max_n)
        if read.truncated:
            msg = f'the cluster holds more than {CLUSTER_POOL_FACTOR * max_n} items with a vector'
            raise ValueError(msg)
        wire = [to_wire(uuid.UUID(i)) for i in read.ids]
        return _subsample(wire, read.matrix, max_n)

    # Remaining branch: scope is 'residual' (the only other value start_job accepts).
    from src.services.curation.clustering.residual_fetch import fetch_residual_embeddings

    async with open_session() as session:
        ids, embeddings = await fetch_residual_embeddings(session, project, exclude_holdout=True)
    return _subsample(ids, embeddings, max_n)


def _build_reducer() -> Any:
    """Lazy ``import umap`` -- mirrors ``clustering.embedding_reduce._build_cpu_reducer``
    so importing this module (or running its non-fit tests) never requires
    ``umap-learn`` to be installed. CPU-only (no cuML branch): the
    compute budget already treats 2-d UMAP as job-only/background
    (10-30 min CPU at 128k), and this is explicitly a low-priority
    concern -- a GPU path can be added later without touching the on-disk
    state format if the CPU wall-clock proves annoying in practice."""
    import umap

    return umap.UMAP(
        n_components=VIZ_N_COMPONENTS,
        n_neighbors=VIZ_N_NEIGHBORS,
        min_dist=VIZ_MIN_DIST,
        metric=VIZ_METRIC,
        random_state=VIZ_RANDOM_STATE,
    )


def _save_reducer(reducer: Any) -> None:
    """Provenance-only persist -- see module docstring: nothing ever
    reloads this to `.transform()` new points, so a save failure must
    never fail the job (logged, not raised)."""
    try:
        save_reducer(reducer, state_id=VIZ_REDUCER_STATE_ID)
    except OSError as exc:
        logger.warning('curation_umap_viz_state_save_failed', error=str(exc))


async def _save_run_metadata(
    *, scope: str, cluster_uid: uuid.UUID | None, n_points: int, fitted_at: str
) -> None:
    """The project's current view state (one ``projection_states`` row): metadata only, the
    reducer blob is behind the storage seam and the row names its key."""
    project_id = await bound_project_id()
    try:
        async with async_session_factory()() as session, project_tx(session, project_id):
            await settings_repo.put_projection_state(
                session,
                project_id,
                projection_version=VIZ_PROJECTION_NUMBER,
                scope=scope,
                cluster_uid=cluster_uid,
                n_points=n_points,
                n_components=VIZ_N_COMPONENTS,
                metric=VIZ_METRIC,
                fitted_at=datetime.fromisoformat(fitted_at),
                reducer_storage_key=reducer_stored(state_id=VIZ_REDUCER_STATE_ID),
            )
    except SQLAlchemyError as exc:
        logger.warning('curation_umap_viz_state_metadata_save_failed', error=str(exc))


WRITE_CHUNK = 1_000
"""Wire ids turned into item keys per read, and rows written per upsert."""


async def _write_coordinates(
    open_session: OpenSession, project: uuid.UUID, ids: list[str], xy: np.ndarray
) -> int:
    """Write one ``item_projections`` row per id under the projection analyser; returns how many
    were written (an id no item holds any more is skipped). One key read and one upsert per chunk."""
    from src.db.repos.analysers import get_or_create_analyser
    from src.db.repos.items import item_keys_by_crop_id
    from src.db.repos.results import ResultWrite, upsert_results

    async with open_session() as session:
        analyser = await get_or_create_analyser(
            session,
            kind='projection',
            name='umap',
            version=VIZ_PROJECTION_VERSION,
            params={
                'n_components': VIZ_N_COMPONENTS,
                'n_neighbors': VIZ_N_NEIGHBORS,
                'min_dist': VIZ_MIN_DIST,
                'metric': VIZ_METRIC,
                'random_state': VIZ_RANDOM_STATE,
            },
        )
    n_written = 0
    for start in range(0, len(ids), WRITE_CHUNK):
        chunk = ids[start : start + WRITE_CHUNK]
        async with open_session() as session:
            keys = await item_keys_by_crop_id(session, project, chunk)
            rows = [
                {'item_key': keys[crop_id], 'analyser_id': analyser, 'x': float(x), 'y': float(y)}
                for crop_id, (x, y) in zip(
                    chunk, xy[start : start + WRITE_CHUNK].tolist(), strict=True
                )
                if crop_id in keys
            ]
            await upsert_results(session, project, [ResultWrite('item_projections', rows)])
        n_written += len(rows)
    if ids and n_written == 0:
        msg = f'no viz coordinate was written ({len(ids)} items are gone)'
        raise RuntimeError(msg)
    return n_written


async def fit_projection(embeddings: np.ndarray) -> tuple[np.ndarray, str]:
    """The one function in this module that fits UMAP (note: fits only —
    despite the module writing coordinates elsewhere, this function does
    not itself touch the store; :func:`_write_coordinates` does that
    separately). Only ever called from :func:`run_projection_job` (module
    docstring point 2) -- never from the reference embedding-viz router's GET handler."""
    from datetime import UTC

    reducer = _build_reducer()
    xy_raw = await asyncio.to_thread(reducer.fit_transform, _l2_normalize(embeddings))
    xy = np.asarray(xy_raw, dtype=np.float32)
    _save_reducer(reducer)
    fitted_at = datetime.now(UTC).isoformat()
    return xy, fitted_at


async def run_projection_job(ctx: JobContext) -> dict[str, Any]:
    """Actual compute body: one pool fetch, one UMAP fit, one write. A cancel is checked
    before the fit and before the write (the fit itself cannot be interrupted)."""
    if ctx.project_id is None:
        raise RuntimeError('the projection job needs a project')
    params = ctx.params
    cluster_uid = None if params['cluster_uid'] is None else uuid.UUID(params['cluster_uid'])
    ids, embeddings = await _fetch_pool(
        ctx.session,
        ctx.project_id,
        scope=params['scope'],
        cluster_uid=cluster_uid,
        max_n=params['max_n'],
    )
    await ctx.progress(0, len(ids), 'fitting')
    if not ids:
        return {'n_written': 0}
    if ctx.cancelled():
        return {'cancelled': True}
    xy, fitted_at = await fit_projection(embeddings)
    if ctx.cancelled():
        return {'cancelled': True}
    n_written = await _write_coordinates(ctx.session, ctx.project_id, ids, xy)
    await _save_run_metadata(
        scope=params['scope'], cluster_uid=cluster_uid, n_points=n_written, fitted_at=fitted_at
    )
    return {'n_written': n_written, 'projection_version': VIZ_PROJECTION_VERSION}


__all__ = [
    'DEFAULT_MAX_N',
    'KIND',
    'VIZ_METRIC',
    'VIZ_MIN_DIST',
    'VIZ_N_COMPONENTS',
    'VIZ_N_NEIGHBORS',
    'VIZ_PROJECTION_VERSION',
    'VIZ_RANDOM_STATE',
    'fit_projection',
    'run_projection_job',
    'start',
    'state_dict',
]
