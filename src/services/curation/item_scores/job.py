"""The queued ``item_scores`` job behind ``POST /curation/scores/compute``.

The route queues the job (one at a time per project); a Celery worker runs
:func:`run_scoring_job` over the requested scorers and returns the per-scorer results as the
job's result.

**Per-pool single-fetch design (load-bearing):** not every scorer wants the
same items. Each scorer declares a :attr:`~item_scores.base.CropScorer.pool`
(``'residual'`` or ``'probe_scored'`` — see ``base.py`` for the semantics),
and this module builds each *needed* pool exactly ONCE per job — never
unconditionally, and never once per scorer — then hands each scorer the
pool it asked for:

* ``'residual'`` — :func:`clustering.residual_fetch.fetch_residual_embeddings`.
  The vector read is the dominant cost here (350k crops x 1024-d f32 = 1.43 GB),
  not the math, so scorers sharing this pool (``uniqueness``, ``near_dup``)
  share one fetch. The frozen test holdout is excluded.
* ``'probe_scored'`` — ids only (no embeddings — a ``(n, 0)`` array is
  handed to the scorer): every item the probe names a class for, minus the
  holdout, the excluded and the human-validated items
  (:func:`~src.db.repos.score_reads.probe_scored_crop_ids`). This is the
  pool ``mistakenness`` needs: it audits machine-confident labels via the
  probe's confidence and margin, never embeddings, so the residual pool
  (which excludes exactly the confidently-labeled items mistakenness
  exists to check) was the wrong pool for it.

Each scorer's result is written to ``item_scores`` by :func:`write_scores` under the analyser
(``kind='score'``, the scorer's name and version): one upsert per chunk, the wire ids turned into
item keys once per chunk.

``progress.total`` / ``progress.done`` are the SUM of each requested
scorer's own pool size (a scorer sharing a pool with another requested
scorer counts that pool's size again — this is "work units across
requested scorers", not "distinct items touched this job"). Per-scorer
detail (which pool, how many items in it, how many it actually wrote) is
in ``result.results[scorer_name]`` — additive fields on the existing shape,
not a breaking change to ``/curation/scores/status``.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from src.core.logging import get_logger
from src.services.curation.latest_job import common_state
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.db.session import OpenSession
    from src.schemas.jobs import JobView
    from src.services.curation.item_scores.base import ScoreResult
    from src.tasks.runtime.context import JobContext


logger = get_logger(__name__)

KIND = 'item_scores'
KEY_CHUNK = 1_000
"""Wire ids turned into item keys per read, and rows written per upsert."""


async def start(session: AsyncSession, project: uuid.UUID, scorer_names: list[str]) -> JobRow:
    """Queue the scoring job (409 ``job_busy`` while one is active)."""
    started = await start_job(
        session, KIND, project, params={'scorers': list(scorer_names)}, requested_by='api'
    )
    return started.job


def state_dict(view: JobView | None) -> dict[str, Any]:
    """The ``/scores/status`` wire of a job row."""
    progress = (view.progress if view else None) or {}
    return {
        **common_state(view),
        'scorers': list((view.params or {}).get('scorers', [])) if view else [],
        'processed': int(progress.get('done') or 0),
        'total': int(progress.get('total') or 0),
        'results': dict(((view.result or {}).get('results') or {}) if view else {}),
    }


async def write_scores(
    open_session: OpenSession, project_id: uuid.UUID, result: ScoreResult
) -> int:
    """Write ``result`` to ``item_scores``; returns how many items were not written (a wire id no
    item holds any more). One analyser row, then one key read and one upsert per chunk."""
    from src.db.repos.analysers import get_or_create_analyser
    from src.db.repos.items import item_keys_by_crop_id
    from src.db.repos.results import ResultWrite, upsert_results

    scored_at = datetime.fromisoformat(result.scored_at)
    async with open_session() as session:
        analyser = await get_or_create_analyser(
            session, kind='score', name=result.scorer, version=result.version, params={}
        )
    pending = list(result.scores.items())
    missing = 0
    for start in range(0, len(pending), KEY_CHUNK):
        chunk = pending[start : start + KEY_CHUNK]
        async with open_session() as session:
            keys = await item_keys_by_crop_id(session, project_id, [c for c, _ in chunk])
            rows = [
                {
                    'item_key': keys[crop_id],
                    'kind': result.scorer,
                    'analyser_id': analyser,
                    'score': score,
                    'scored_at': scored_at,
                }
                for crop_id, score in chunk
                if crop_id in keys
            ]
            await upsert_results(session, project_id, [ResultWrite('item_scores', rows)])
        missing += len(chunk) - len(rows)
    if missing:
        logger.warning('curation_scores_items_gone', missing=missing, total=len(pending))
    return missing


async def _build_pools(
    ctx: JobContext, needed: set[str]
) -> dict[str, tuple[list[str], np.ndarray]]:
    """Fetch each needed pool exactly once. ``needed`` is the set of
    ``pool`` values actually declared by the requested scorers — a pool
    nothing asked for is never fetched."""
    from src.db.repos.score_reads import probe_scored_crop_ids
    from src.services.curation.clustering.residual_fetch import fetch_residual_embeddings

    if ctx.project_id is None:
        raise RuntimeError('the scoring job needs a project')
    pools: dict[str, tuple[list[str], np.ndarray]] = {}
    if 'residual' in needed:
        async with ctx.session() as session:
            pools['residual'] = await fetch_residual_embeddings(
                session, ctx.project_id, exclude_holdout=True
            )
    if 'probe_scored' in needed:
        async with ctx.session() as session:
            probe_ids = await probe_scored_crop_ids(session, ctx.project_id)
        pools['probe_scored'] = (probe_ids, np.zeros((len(probe_ids), 0), dtype=np.float32))
    return pools


async def run_scoring_job(ctx: JobContext, scorer_names: list[str]) -> dict[str, Any]:
    """Actual compute body: fetch each pool the requested scorers need (once each), then one
    scorer at a time, writing its scores to the record and reporting progress between
    scorers. A cancel is seen between scorers."""
    from src.services.curation.item_scores import get_scorer

    if ctx.project_id is None:
        raise RuntimeError('the scoring job needs a project')
    scorers = {name: get_scorer(name) for name in scorer_names}
    pools = await _build_pools(ctx, {scorer.pool for scorer in scorers.values()})
    total = sum(len(pools[scorer.pool][0]) for scorer in scorers.values())
    await ctx.progress(0, total, 'scoring')
    results: dict[str, Any] = {}
    processed = 0
    for name in scorer_names:
        if ctx.cancelled():
            break
        scorer = scorers[name]
        ids, embeddings = pools[scorer.pool]
        result = await scorer.score(ids, embeddings, open_session=ctx.session)
        n_failed = await write_scores(ctx.session, ctx.project_id, result)
        if n_failed and n_failed >= len(result.scores):
            msg = f'{name}: no score was written ({n_failed} items are gone)'
            raise RuntimeError(msg)
        results[name] = {
            'n_scored': result.n_scored,
            'n_failed': n_failed,
            'extra': result.extra,
            'pool': scorer.pool,
            'pool_size': len(ids),
        }
        processed += len(ids)
        await ctx.progress(processed, total, name)
    return {'results': results, 'cancelled': ctx.cancelled()}


async def compute_coverage(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    """Per-scorer ``{n_scored, total, pct}`` for ``GET /curation/scores/coverage``: ``total`` is
    the project's items, ``n_scored`` the ``item_scores`` of the
    scorer's kind."""
    from src.db.repos.project_counts import project_totals
    from src.db.repos.score_reads import scored_counts
    from src.services.curation.item_scores import SCORER_METADATA

    totals = (await project_totals(session, [project_id]))[project_id]
    total = totals.items
    counts = await scored_counts(session, project_id)
    coverage: dict[str, Any] = {}
    for scorer_id, meta in SCORER_METADATA.items():
        n = counts.get(scorer_id, 0)
        coverage[scorer_id] = {
            'label': meta['label'],
            'field': meta['requires_field'],
            'n_scored': n,
            'total': total,
            'pct': round(100.0 * n / total, 2) if total else 0.0,
        }
    return coverage


__all__ = [
    'KIND',
    'compute_coverage',
    'run_scoring_job',
    'start',
    'state_dict',
    'write_scores',
]
