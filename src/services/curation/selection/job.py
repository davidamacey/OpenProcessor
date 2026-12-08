"""The queued ``selection`` job behind pool-scale ``POST /curation/select/diverse`` requests.

The select router answers inline when the scoped pool is small enough (see its module
docstring); above the documented sync-ops budget it queues this job instead. A Celery worker runs
:func:`run_selection_job`: k-center-greedy at pool scale (n~128k, k~1000) is 1-2 minutes of CPU,
too slow for a request.

Read-only: the job reads the pool's vectors from the record in one statement and returns the
selected ids as its result; it writes nothing else.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger
from src.services.curation.latest_job import common_state
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    import uuid

    import numpy as np
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow
    from src.schemas.jobs import JobView
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND = 'selection'


async def start(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    k: int,
    seed_crop_id: str | None,
    scope: dict[str, Any],
    max_n: int,
) -> JobRow:
    """Queue the selection (409 ``job_busy`` while one is active). ``scope`` is the request's scope
    dumped as JSON: the job rebuilds the pool's filter from it."""
    started = await start_job(
        session,
        KIND,
        project,
        params={'k': k, 'seed_crop_id': seed_crop_id, 'scope': scope, 'max_n': max_n},
        requested_by='api',
    )
    return started.job


def state_dict(view: JobView | None) -> dict[str, Any]:
    """The ``/select/status`` wire of a job row."""
    params = (view.params if view else None) or {}
    progress = (view.progress if view else None) or {}
    stored = (view.result or {}).get('selection') if view else None
    # The picked ids are served a page at a time (GET /select/diverse/{job_id}/items), not here.
    result = (
        None
        if stored is None
        else {
            **{key: value for key, value in stored.items() if key != 'crop_ids'},
            'n_selected': len(stored.get('crop_ids') or []),
        }
    )
    return {
        **common_state(view),
        'k': int(params.get('k') or 0),
        'scope': dict(params.get('scope') or {}),
        'n_pool': int(progress.get('total') or 0),
        'result': result,
    }


async def run_selection_job(ctx: JobContext) -> dict[str, Any]:
    """Actual compute body: one pool read (capped only by the generous job-path ``max_n``), one
    ``k_center_greedy`` call, done. A cancel is checked once before the (uninterruptible) greedy
    call: its tight numpy loop has no natural point to look inside. The read's transaction ends
    before the compute starts."""
    from src.services.curation.selection import k_center_greedy
    from src.services.curation.selection.pool_fetch import fetch_pool, l2_normalize, open_pool
    from src.services.curation.selection.scope import pool_scope_of

    params = ctx.params
    if ctx.cancelled():
        return {'cancelled': True}
    scope = pool_scope_of(params['scope'])
    project = ctx.project_id
    if project is None:
        msg = 'a selection job belongs to a project'
        raise ValueError(msg)
    async with ctx.session() as session:
        pool = await fetch_pool(
            session, project, await open_pool(session, project, scope), cap=params['max_n']
        )
    if pool.truncated:
        msg = f'the scope holds more than {params["max_n"]} items with a vector; narrow the scope'
        raise ValueError(msg)
    ids, embeddings = pool.ids, pool.matrix
    await ctx.progress(0, len(ids), 'selecting')
    if not ids:
        return {
            'selection': {'crop_ids': [], 'method': 'kcenter_greedy', 'version': 'v1', 'n_pool': 0}
        }
    seed_idx: int | None = None
    if params['seed_crop_id'] is not None:
        with contextlib.suppress(ValueError):
            seed_idx = ids.index(params['seed_crop_id'])
    selected_idx: np.ndarray = k_center_greedy(
        l2_normalize(embeddings), params['k'], seed_idx=seed_idx
    )
    return {
        'selection': {
            'crop_ids': [ids[i] for i in selected_idx.tolist()],
            'method': 'kcenter_greedy',
            'version': 'v1',
            'n_pool': len(ids),
        }
    }


__all__ = ['KIND', 'run_selection_job', 'start', 'state_dict']
