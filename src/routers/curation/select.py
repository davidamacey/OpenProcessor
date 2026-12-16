"""``POST /curation/select/diverse`` and its ``status`` / ``cancel`` lifecycle.

Pool-scale k-center-greedy selection over the primary item space's vectors, read from the
record; the ranking, the flag and the compute budgets live in
:mod:`src.services.curation.diverse_order`. Read-only: nothing is written.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.session import project_tx
from src.domain.item_filter import ItemFilter
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._item_models import CropsPageResponse
from src.services.curation import project_features
from src.services.curation.crop_browse import crops_page
from src.services.curation.crop_listing import crop_records_by_wire_ids
from src.services.curation.diverse_limits import DIVERSE_SELECT_MAX_K
from src.services.curation.diverse_order import job_max_n, max_n, sync_max_ops
from src.services.curation.list_cursor import CursorError
from src.services.curation.selection import k_center_greedy
from src.services.curation.selection.pages import SORT_ID, page_slice, stored_selection
from src.services.curation.selection.pool_fetch import (
    PoolSpaceError,
    fetch_pool,
    l2_normalize,
    open_pool,
    pool_count,
)
from src.services.curation.selection.scope import pool_scope
from src.services.curation.wire import serialize_records


if TYPE_CHECKING:
    from src.services.curation.selection.pool_fetch import PoolRead
    from src.services.curation.selection.scope import PoolScope

# =============================================================================
# POST /curation/select/diverse
# =============================================================================


class SelectDiverseScope(BaseModel):
    """Which crops the selection draws from. Every field optional;
    combining ``cluster_uid`` + ``review_tab`` + ``item_filter`` intersects
    them (AND), matching ``GET /curation/crops``'s own filter-combination style."""

    cluster_uid: uuid.UUID | None = None
    review_tab: str | None = Field(
        default=None,
        description='A GET /curation/review/{tab} tab id — reuses its match logic verbatim.',
    )
    item_filter: ItemFilter | None = Field(
        default=None,
        description=(
            'The Workspace item filter, the same body the list routes and bulk selections take; '
            'ignored items are left out unless it asks for them.'
        ),
    )


class SelectDiverseRequest(BaseModel):
    scope: SelectDiverseScope = Field(default_factory=SelectDiverseScope)
    k: int = Field(..., ge=1, le=DIVERSE_SELECT_MAX_K)
    seed_crop_id: str | None = None


def _pool_scope(scope: SelectDiverseScope) -> PoolScope:
    try:
        return pool_scope(
            item_filter=scope.item_filter,
            review_tab=scope.review_tab,
            cluster_uid=scope.cluster_uid,
        )
    except ValueError as exc:  # includes a filter family that has not moved to the record
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post('/select/diverse')
async def select_diverse(payload: SelectDiverseRequest, session: DbSessionDep) -> Any:
    """Pool-scale diversity selection — k-center-greedy over an arbitrary
    scope (cluster / review tab / item filter), bigger than what fits
    in one ``GET /curation/crops`` page.

    Answers inline (``200``, ``{crop_ids, method, version, n_pool}``) when
    the scoped pool is small enough per ``OP_SELECT_SYNC_MAX_OPS``;
    otherwise queues a ``selection`` job and returns ``202`` with
    ``{job_id, status: 'queued', ...}`` (409 ``job_busy`` while one is active) — poll ``GET /curation/select/status``.
    Read-only: the pool is read from the record and nothing is written.
    """
    if not (await project_features.current()).select_diverse:
        raise HTTPException(
            status_code=400,
            detail='diversity selection is off for this project (turn it on under Features)',
        )

    scope = _pool_scope(payload.scope)
    project = current_project_id()
    fetch_cap = max_n()
    # A cheap capped count decides sync-vs-job before any vector is read; one more than the cap is
    # enough to know the pool does not fit. The pool is read in the same transaction, then the
    # session is released before the selection computes.
    async with project_tx(session, project):
        try:
            query = await open_pool(session, project, scope)
        except PoolSpaceError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        n_estimate = await pool_count(session, project, query, cap=fetch_cap + 1)
        pool: PoolRead | None = None
        if n_estimate <= fetch_cap and n_estimate * payload.k <= sync_max_ops():
            pool = await fetch_pool(session, project, query, cap=fetch_cap)

    # A pool that outgrew the cap between the count and the read (concurrent writes) falls through to
    # the job path rather than answering over a partial pool.
    if pool is not None and not pool.truncated:
        ids = pool.ids
        if not ids:
            return {'crop_ids': [], 'method': 'kcenter_greedy', 'version': 'v1', 'n_pool': 0}
        seed_idx = (
            ids.index(payload.seed_crop_id)
            if payload.seed_crop_id is not None and payload.seed_crop_id in ids
            else None
        )
        order_idx = k_center_greedy(l2_normalize(pool.matrix), payload.k, seed_idx=seed_idx)
        return {
            'crop_ids': [ids[i] for i in order_idx.tolist()],
            'method': 'kcenter_greedy',
            'version': 'v1',
            'n_pool': len(ids),
        }

    from src.services.curation.selection import job as select_job

    await select_job.start(
        session,
        project,
        k=payload.k,
        seed_crop_id=payload.seed_crop_id,
        scope=payload.scope.model_dump(mode='json'),
        max_n=job_max_n(),
    )
    return JSONResponse(status_code=202, content=await _state(session))


async def _state(session: Any) -> dict[str, Any]:
    from src.services.curation.latest_job import latest_job
    from src.services.curation.selection import job as select_job

    return select_job.state_dict(await latest_job(session, select_job.KIND))


@router.get('/select/status')
async def select_status(session: DbSessionDep) -> dict[str, Any]:
    """Poll a queued ``POST /curation/select/diverse`` job. ``result`` is populated once
    ``status == 'completed'`` with the same ``{crop_ids, method, version, n_pool}`` shape the
    sync path returns directly."""
    return await _state(session)


@router.get(
    '/select/diverse/{job_id}/items',
    response_model=None,
    responses={200: {'model': CropsPageResponse}},
)
async def select_diverse_items(
    job_id: uuid.UUID,
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> dict[str, Any]:
    """One page of the items a finished diverse selection picked, in pick order.

    Same wire items as ``GET /crops``; ``total`` is the number picked. 404 for a job that is not
    this project's selection, 409 while it has not completed."""
    job_status, selection = await stored_selection(session, job_id)
    if job_status != 'completed':
        raise HTTPException(status_code=409, detail=f'the selection is {job_status}, not completed')
    ids: list[str] = list(selection.get('crop_ids') or [])
    try:
        wanted, next_cursor = page_slice(ids, cursor=cursor, limit=limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    found = await crop_records_by_wire_ids(session, current_project_id(), wanted)
    return crops_page(
        total=len(ids),
        next_cursor=next_cursor,
        limit=limit,
        crops=serialize_records(found, probe_floor=await project_features.probe_floor()),
        sort_applied=SORT_ID,
        method=selection.get('method'),
        version=selection.get('version'),
        n_pool=selection.get('n_pool'),
    )


@router.post('/select/cancel')
async def select_cancel(session: DbSessionDep) -> dict[str, Any]:
    from src.services.curation.latest_job import cancel_latest
    from src.services.curation.selection import job as select_job

    cancelled = await cancel_latest(session, select_job.KIND)
    return {'cancelled': cancelled, **await _state(session)}


__all__ = ['SelectDiverseRequest', 'SelectDiverseScope']
