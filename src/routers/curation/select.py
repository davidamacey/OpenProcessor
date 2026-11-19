"""``POST /curation/select/diverse`` and its ``status`` / ``cancel`` lifecycle.

Pool-scale k-center-greedy selection over crop ``pe_embedding`` vectors; the
ranking, the flag and the compute budgets live in
:mod:`src.services.curation.diverse_order`. Read-only: nothing is written to
OpenSearch.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import HTTPException, Query
from fastapi.responses import JSONResponse
from opensearchpy.exceptions import OpenSearchException
from pydantic import BaseModel, Field

from src.config.curation_accessors import items_index
from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.domain.embedding_spaces import Target
from src.domain.embedding_state import embedded_clause
from src.domain.item_filter import ItemFilter
from src.routers.curation._common import OpenSearchDep, router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._item_models import CropsPageResponse
from src.services.curation import review_queries
from src.services.curation.cluster_cards import attach_item_display_nos
from src.services.curation.crop_browse import crops_page
from src.services.curation.crop_listing import crops_by_ids
from src.services.curation.diverse_limits import DIVERSE_SELECT_MAX_K
from src.services.curation.diverse_order import diverse_enabled, job_max_n, max_n, sync_max_ops
from src.services.curation.image_join import resolve_filter_join
from src.services.curation.item_filter import item_filter_clauses, visibility_clauses
from src.services.curation.list_cursor import CursorError
from src.services.curation.selection import k_center_greedy
from src.services.curation.selection.pages import SORT_ID, page_slice, stored_selection
from src.services.curation.selection.pool_fetch import fetch_pool_embeddings, l2_normalize
from src.services.embedding_spaces.readers import item_write_fields
from src.services.embedding_spaces.resolve import embedding_space


if TYPE_CHECKING:
    from collections.abc import Sequence

# =============================================================================
# POST /curation/select/diverse
# =============================================================================


class SelectDiverseScope(BaseModel):
    """Which crops the selection draws from. Every field optional;
    combining ``cluster_uid`` + ``review_tab`` + ``filters`` intersects
    them (AND), matching ``GET /curation/crops``'s own filter-combination style."""

    cluster_uid: uuid.UUID | None = None
    review_tab: str | None = Field(
        default=None,
        description='A GET /curation/review/{tab} tab id — reuses its match logic verbatim.',
    )
    filters: dict[str, Any] | None = Field(
        default=None,
        description=(
            'Generic exact-match term filters keyed by OpenSearch field name '
            '(e.g. {"class_id": 7}). List values become a `terms` clause.'
        ),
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


def _build_scope_query(
    scope: SelectDiverseScope,
    embedding_field: str,
    filter_clauses: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Translate a ``SelectDiverseScope`` into an OpenSearch bool query.

    ``test_holdout=true`` crops are always excluded — no scope can opt
    back in; this is a training-selection-adjacent
    operation and must never leak the frozen holdout into what gets
    labeled next).
    """
    must: list[dict[str, Any]] = [embedded_clause(embedding_field)]
    must_not: list[dict[str, Any]] = [{'term': {'test_holdout': True}}]

    if scope.cluster_uid is not None:
        must.append({'term': {'cluster_uid': str(scope.cluster_uid)}})

    if scope.review_tab:
        # Reuses the exact tab match logic GET /curation/review/{tab} uses — no
        # duplicated/drifting definition of what a tab means. Raises
        # HTTPException(400) for an unknown tab, same as that endpoint.
        tab_must, tab_must_not, _reason = review_queries.build_tab_query(
            scope.review_tab, include_test=False, text=None, max_rank=None
        )
        must.extend(tab_must)
        must_not.extend(tab_must_not)

    must.extend(filter_clauses)

    if scope.filters:
        for field_name, value in scope.filters.items():
            if isinstance(value, list):
                must.append({'terms': {field_name: value}})
            else:
                must.append({'term': {field_name: value}})

    return {'bool': {'must': must, 'must_not': must_not}}


async def _item_filter_clauses(
    opensearch: Any, item_filter: ItemFilter | None
) -> list[dict[str, Any]]:
    """The clauses of the Workspace filter in the scope; a bad band or area is a 400."""
    if item_filter is None:
        return []
    try:
        join = await resolve_filter_join(opensearch, item_filter)
        return [
            *item_filter_clauses(item_filter, embedding=await item_write_fields(), image_join=join),
            *visibility_clauses(
                include_test=False, include_excluded='excluded' in item_filter.review_status
            ),
        ]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post('/select/diverse')
async def select_diverse(
    payload: SelectDiverseRequest, opensearch: OpenSearchDep, session: DbSessionDep
) -> Any:
    """Pool-scale diversity selection — k-center-greedy over an arbitrary
    scope (cluster / review tab / generic filters), bigger than what fits
    in one ``GET /curation/crops`` page.

    Answers inline (``200``, ``{crop_ids, method, version, n_pool}``) when
    the scoped pool is small enough per ``OP_SELECT_SYNC_MAX_OPS``;
    otherwise queues a ``selection`` job and returns ``202`` with
    ``{job_id, status: 'queued', ...}`` (409 ``job_busy`` while one is active) — poll ``GET /curation/select/status``.
    Never writes anything to OpenSearch (read-only selection).
    """
    if not diverse_enabled():
        raise HTTPException(
            status_code=400,
            detail='diversity selection is disabled (set OP_SELECT_DIVERSE_ENABLED=1 to enable)',
        )

    embedding_field = (await embedding_space(Target.ITEM)).vector_field
    query = _build_scope_query(
        payload.scope,
        embedding_field,
        await _item_filter_clauses(opensearch, payload.scope.item_filter),
    )

    # Peek at the pool size first (a cheap count, not a fetch) so we can
    # decide sync-vs-job without paying for an embeddings fetch we might
    # throw away. Falling back to "assume large" on a count failure is the
    # safe direction — worst case we start an unnecessary job, never block
    # the request on an OpenSearch outage.
    try:
        count_resp = await opensearch.count(index=items_index(), body={'query': query})
        n_estimate = int(count_resp.get('count', 0))
    except OpenSearchException:
        n_estimate = job_max_n() + 1  # force the job path

    fetch_cap = max_n()
    sync_ops = sync_max_ops()
    fits_sync_fetch = n_estimate <= fetch_cap
    fits_sync_ops = n_estimate * payload.k <= sync_ops

    if fits_sync_fetch and fits_sync_ops:
        ids, embeddings, truncated = await fetch_pool_embeddings(
            opensearch, items_index(), query, cap=fetch_cap, embedding_field=embedding_field
        )
        if truncated:
            # The count-based estimate underestimated (race with concurrent
            # writes) — fall through to the job path rather than silently
            # answering over a partial pool.
            pass
        else:
            seed_idx: int | None = None
            if payload.seed_crop_id is not None and payload.seed_crop_id in ids:
                seed_idx = ids.index(payload.seed_crop_id)
            if not ids:
                return {'crop_ids': [], 'method': 'kcenter_greedy', 'version': 'v1', 'n_pool': 0}
            order_idx = k_center_greedy(l2_normalize(embeddings), payload.k, seed_idx=seed_idx)
            crop_ids = [ids[i] for i in order_idx.tolist()]
            return {
                'crop_ids': crop_ids,
                'method': 'kcenter_greedy',
                'version': 'v1',
                'n_pool': len(ids),
            }

    from src.services.curation.selection import job as select_job

    await select_job.start(
        session,
        current_project_id(),
        index=items_index(),
        query=query,
        k=payload.k,
        seed_crop_id=payload.seed_crop_id,
        scope=payload.scope.model_dump(),
        max_n=job_max_n(),
        embedding_field=embedding_field,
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
    opensearch: OpenSearchDep,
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
    crops = await crops_by_ids(opensearch, wanted)
    await attach_item_display_nos(crops)
    return crops_page(
        total=len(ids),
        next_cursor=next_cursor,
        limit=limit,
        crops=crops,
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
