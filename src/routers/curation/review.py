"""Curation review-queue router — ``GET /curation/review/*``.

``POST /review/new_class_proposals/resolve`` lives in the sibling
``review_resolve.py`` module, ``GET /review/new_class_proposals/summary``
in ``review_proposals.py`` and the raw-label aggregations in
``review_terms.py``, all registered on this same shared ``router``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, HTTPException, Path as PathParam, Query

from src.config.faces import faces_enabled
from src.config.project_context import current_project, current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.db.session import project_tx
from src.domain.wire_ids import WireIdError, to_uuid
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._item_filter_params import ItemFilterQuery
from src.routers.curation._page_models import ReviewLocateResponse, ReviewQueuePage
from src.routers.curation._review_params import (
    BlurQ,
    CombineConflictQ,
    IncludeTest,
    MistakeQ,
    NearDupQ,
    OnNegativeFrameQ,
    RegionStatusQ,
    RegionTextMatchQ,
    SortQ,
    SourceQ,
    TextQ,
)
from src.routers.curation._review_tab_models import ReviewTabsResponse
from src.schemas.curation.config_common import ApiErrorResponse
from src.services.curation import (
    processing_store,
    project_features,
    review_empty_reason,
    review_reasons,
    review_sorts,
)
from src.services.curation.list_cursor import CursorError
from src.services.curation.list_locate import Absent
from src.services.curation.review_filters import REGION_STATUS_DEFAULT, ReviewFilters
from src.services.curation.review_listing import (
    review_locate as review_locate_item,
    review_page,
    review_tab_totals,
)
from src.services.curation.review_tab_status import absent_queues, has_pending_audit
from src.services.curation.review_tabs import QUEUES, default_tab, review_tab_catalog
from src.services.curation.wire import serialize_records


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_TAB_DESCRIPTION = 'One of: ' + ' | '.join(QUEUES)
_NOT_A_QUEUE: dict[int | str, dict[str, Any]] = {404: {'model': ApiErrorResponse}}


def _review_filters(
    item_filter: ItemFilterQuery,
    include_test: IncludeTest = False,
    text: TextQ = None,
    region_text_match: RegionTextMatchQ = None,
    min_blur_ratio: BlurQ = None,
    min_mistakenness: MistakeQ = None,
    hide_near_duplicates: NearDupQ = False,
    source: SourceQ = None,
    region_status: RegionStatusQ = REGION_STATUS_DEFAULT,
    combine_conflict: CombineConflictQ = False,
    on_negative_frame: OnNegativeFrameQ = None,
) -> ReviewFilters:
    return ReviewFilters(
        include_test=include_test,
        text=text,
        region_text_match=region_text_match,
        max_rank=item_filter.max_rank,
        min_blur_ratio=min_blur_ratio,
        min_mistakenness=min_mistakenness,
        hide_near_duplicates=hide_near_duplicates,
        source=source,
        item=item_filter.model_copy(update={'max_rank': None}),
        region_status=region_status,
        combine_conflict=combine_conflict,
        on_negative_frame=on_negative_frame,
    )


ReviewFiltersDep = Annotated[ReviewFilters, Depends(_review_filters)]


def _queue(
    tab: Annotated[str, PathParam(description=_TAB_DESCRIPTION)],
) -> str:
    """The queue a ``/review/{tab}`` path names. The other tab ids are ``review_tab`` filter values
    only, so they answer 404 here."""
    if tab not in QUEUES:
        raise api_error(
            404,
            'not_a_queue',
            f'{tab!r} is not a review queue; choose from {", ".join(QUEUES)}. '
            'Filter any list with review_tab instead.',
        )
    return tab


QueueDep = Annotated[str, Depends(_queue)]


async def _order(tab: str, sort: str | None, session: AsyncSession) -> tuple[str, str, str | None]:
    """``(record sort id, applied id, fallback reason)`` of the sort asked for."""
    try:
        return await review_sorts.build_sort(
            sort,
            tab=tab,
            session=session,
            project_id=current_project_id(),
            features=await project_features.current(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _not_moved(exc: FilterNotMovedError) -> HTTPException:
    """The served sentence naming the family that has not moved."""
    return HTTPException(status_code=400, detail=str(exc))


async def _serves_faces(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the face filters are listed: the project is a workspace that stores the stage ``face_traits`` and
    the server has faces on. A library, or a workspace that never opted in, has no workspace faces to filter."""
    kind = current_project().record.kind
    if kind != 'workspace' or not faces_enabled():
        return False
    async with project_tx(session, project_id):
        return await processing_store.runs_stage(session, project_id, kind, 'face_traits')


@router.get('/review/tabs', response_model=ReviewTabsResponse)
async def review_tabs(session: DbSessionDep, filters: ReviewFiltersDep) -> dict[str, Any]:
    """The review queues in order: ``id``, ``label``, ``description``, the ``filters`` each honors,
    their ``filter_defaults`` and self-describing ``filter_specs``, and ``count``, the items the
    queue holds under the filter the request carries (the same filter ``GET /review/{queue}``
    takes), with ``count_capped`` and ``count_unknown`` as a list states its total. A queue whose
    filter family has not moved is listed with ``available`` false and its reason, never as zero.
    A queue that cannot fill is not listed: the audit queue exists only while a drawn sample is
    pending, the region queue only while a region profile is active, and ``GET /next_steps`` says
    what to do. Must be registered before ``GET /review/{tab}`` so it isn't shadowed as
    ``tab='tabs'``.

    Also carries ``empty_state`` -- ``{has_probe_predictions, has_item_scores,
    has_unembedded_items, suggested_reprocess}`` -- computed once here so a client can annotate any
    queue's zero-result state (the same reasons ``GET /review/{queue}``'s own
    ``empty_reason`` uses) without a per-queue round trip.
    """
    project_id = current_project_id()
    empty_state = await review_empty_reason.review_tabs_empty_state(session, project_id)
    absent = absent_queues(has_pending_audit=await has_pending_audit(session, project_id))
    queues = [
        t
        for t in review_tab_catalog(faces=await _serves_faces(session, project_id))
        if t['id'] not in absent
    ]
    try:
        totals = await review_tab_totals(session, project_id, [t['id'] for t in queues], filters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    tabs = []
    for queue in queues:
        found = totals[queue['id']]
        total = found.total
        tabs.append(
            {
                **queue,
                'count': total.n if total else 0,
                'count_capped': bool(total and total.capped),
                'count_unknown': bool(total and total.unknown),
                'available': total is not None,
                'unavailable_reason': found.unavailable,
            }
        )
    return {
        'tabs': tabs,
        'default_tab': default_tab(tabs),
        'empty_state': empty_state,
    }


@router.get(
    '/review/{tab}',
    response_model=None,
    responses={200: {'model': ReviewQueuePage}, **_NOT_A_QUEUE},
)
async def review_queue(
    tab: QueueDep,
    session: DbSessionDep,
    filters: ReviewFiltersDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 30,
    sort: SortQ = None,
) -> dict[str, Any]:
    """One review queue, read from the record, plus a ``reason`` string that explains why the crop
    landed in it. Items a human already validated are excluded from every queue, except the
    model-disagreement source of ``disagreements`` and ``regions``, which reviews the region
    annotation independently of the item's class validation. Order: the applied sort
    (``sort_applied``), then ``crop_id``. A queue of a family that has not moved answers 400 and
    names the family. A tab id that is not a queue answers 404 ``not_a_queue``.
    """
    if review_empty_reason.region_queue_is_off(tab):
        return {
            'total': 0,
            'total_capped': False,
            'total_unknown': False,
            'next_cursor': None,
            'limit': limit,
            'items': [],
            'sort_applied': sort or 'default',
            'sort_options': [],
            'sort_fallback_reason': None,
            'empty_reason': review_empty_reason.REGION_PROFILE_OFF_REASON,
            # The off profile serves no queue, so nothing is hidden from it.
            'hidden': {'test_holdout': 0, 'excluded': 0, 'capped': False},
        }
    project_id = current_project_id()
    order, applied, fallback = await _order(tab, sort, session)
    sort_options = await review_sorts.sort_options(
        tab, session, project_id, await project_features.current(), applied=applied
    )
    try:
        page = await review_page(
            session, project_id, tab, filters, order=order, cursor=cursor, limit=limit
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except FilterNotMovedError as exc:
        raise _not_moved(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    reason = review_reasons.queue_reason(tab, filters.region_status)
    items = serialize_records(page.records, probe_floor=await project_features.probe_floor())
    for item, record in zip(items, page.records, strict=True):
        item['reason'] = (
            review_reasons.region_reason(record, reason) if tab == 'regions' else reason
        )
    total = page.counts.total
    empty_reason = (
        await review_empty_reason.compute_empty_reason(tab, filters, session, project_id)
        if total.n == 0 and not total.unknown
        else None
    )
    return {
        'total': total.n,
        'total_capped': total.capped,
        'total_unknown': total.unknown,
        'next_cursor': page.next_cursor,
        'limit': limit,
        'items': items,
        'sort_applied': applied,
        'sort_options': sort_options,
        'sort_fallback_reason': fallback,
        'empty_reason': empty_reason,
        'hidden': page.counts.hidden_wire(),
    }


@router.get(
    '/review/{tab}/locate',
    response_model=None,
    responses={200: {'model': ReviewLocateResponse}, **_NOT_A_QUEUE},
)
async def review_locate(
    tab: QueueDep,
    crop_id: Annotated[str, Query(description='The item to find.')],
    session: DbSessionDep,
    filters: ReviewFiltersDep,
    sort: SortQ = None,
) -> dict[str, Any]:
    """Where ``crop_id`` sits in the queue ``GET /review/{tab}`` would serve
    for the same filters and sort.

    ``{crop_id, in_queue, index, total, total_capped, total_unknown, index_capped, cursor_before,
    cursor_after, reason, sort_applied, sort_fallback_reason}``: ``index`` is the 0-based position.
    ``cursor_before`` starts a page at the item (null for the first row), ``cursor_after`` resumes
    right after it. Out of the queue: ``index`` and the cursors null and ``reason`` ``not_found``
    (no such item) or ``filtered_out``.
    """
    order, applied, fallback = await _order(tab, sort, session)
    out: dict[str, Any] = {
        'crop_id': crop_id,
        'in_queue': False,
        'index': None,
        'total': 0,
        'total_capped': False,
        'total_unknown': False,
        'index_capped': False,
        'cursor_before': None,
        'cursor_after': None,
        'reason': None,
        'sort_applied': applied,
        'sort_fallback_reason': fallback,
    }
    if review_empty_reason.region_queue_is_off(tab):
        return {**out, 'reason': 'region_profile_off'}
    try:
        wanted = to_uuid(crop_id)
    except WireIdError:
        return {**out, 'reason': 'not_found'}
    try:
        found = await review_locate_item(
            session, current_project_id(), tab, filters, order=order, crop_id=wanted
        )
    except FilterNotMovedError as exc:
        raise _not_moved(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(found.where, Absent):
        return {**out, **found.total.as_wire(), 'reason': found.where.reason}
    return {**out, 'in_queue': True, **found.where.as_capped_wire()}
