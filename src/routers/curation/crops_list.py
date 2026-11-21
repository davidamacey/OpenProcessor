"""Curation router sub-module — item (crop) browse: ``GET /crops`` and ``GET /crops/{crop_id}``."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import HTTPException, Query
from fastapi.responses import JSONResponse

from src.config.curation_accessors import items_index
from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.db.queries.keyset import SortNotMovedError
from src.domain.wire_ids import WireIdError, to_uuid
from src.routers._errors import server_error
from src.routers.curation._common import OpenSearchDep, router
from src.routers.curation._crop_params import CropBrowseQuery, crop_filter, resolve_listing
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._item_filter_params import ItemFilterQuery
from src.routers.curation._item_models import CropLocate, CropsPageResponse, ItemDoc
from src.services.curation.crop_browse import crops_page, parse_crop_sort
from src.services.curation.crop_listing import (
    MAX_IDS,
    crop_locate,
    crop_page,
    crop_records_by_ids,
    crops_by_ids,
    hidden_wire,
)
from src.services.curation.crop_orders import CORE_FIRST_SORT, ordered_crops_page
from src.services.curation.list_cursor import CursorError
from src.services.curation.list_locate import Absent
from src.services.curation.wire import serialize_records
from src.services.curation.wire_record import serialize_record_detail


def _crop_uuid(wire_id: str) -> uuid.UUID:
    try:
        return to_uuid(wire_id)
    except WireIdError as exc:
        raise HTTPException(status_code=400, detail=f'{wire_id!r} is not a crop id') from exc


def _not_moved(exc: FilterNotMovedError | SortNotMovedError) -> HTTPException:
    """The served sentence naming the family that has not moved."""
    return HTTPException(status_code=400, detail=str(exc))


def _json(page: dict[str, Any]) -> JSONResponse:
    """``page`` as the response body, encoded once. A plain ``dict`` return goes through
    FastAPI's ``jsonable_encoder``, which cost about six times the item serializer per row on a
    page of items that are already JSON types (https://fastapi.tiangolo.com/advanced/response-directly/)."""
    return JSONResponse(page)


@router.get('/crops', response_model=None, responses={200: {'model': CropsPageResponse}})
async def list_crops(
    opensearch: OpenSearchDep,
    session: DbSessionDep,
    item_filter: ItemFilterQuery,
    browse: CropBrowseQuery,
    # Annotated defaults (not `= Query(...)`) so direct Python callers such
    # as GET /classes/{id}/crops get real values, not FieldInfo objects.
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ids: Annotated[
        str | None,
        Query(
            description=(
                'Comma-separated crop ids (max 500): return exactly these items in this '
                'order, missing ids dropped. Every other filter is ignored.'
            )
        ),
    ] = None,
) -> JSONResponse:
    """Cursor-paged crop browse with the standard filter set.

    ``next_cursor`` resumes the same sort; the page is as deep as the list. The computed orders
    ``order=outliers`` and ``order=diverse`` rank the matched pool in memory and serve one bounded
    page of at most ``limit`` items with ``next_cursor: null``; ``order=core_first`` pages by cursor.

    ``test_holdout=true`` rows are filtered out unless ``include_test``.
    ``class_excluded=true`` (human-ignored) rows are filtered out unless
    ``include_excluded`` — set it to review the ignore bucket.

    Primary-subject filters (all default off → no behavior change):
    ``max_rank`` keeps only crops whose ``crop_rank_in_image <= max_rank``
    (e.g. 1 = largest only, 2 = largest + 2nd). ``min_blur_ratio`` keeps crops
    at or above a clarity threshold (the labeler slider); crops with no blur
    score are NOT dropped. ``classifier_conf_lt`` mines the "model wasn't sure" pool —
    crops a classifier scored below the value (``confidence``) OR that have no classifier
    prediction at all (blind spots).
    """
    if ids is not None:
        wanted = list(dict.fromkeys(i for i in (x.strip() for x in ids.split(',')) if i))
        if len(wanted) > MAX_IDS:
            raise HTTPException(status_code=400, detail=f'at most {MAX_IDS} ids per request')
        found = await crop_records_by_ids(
            session, current_project_id(), [_crop_uuid(w) for w in wanted]
        )
        return _json(
            crops_page(
                total=len(found),
                next_cursor=None,
                limit=len(wanted),
                crops=serialize_records(found),
                sort_applied='ids',
            )
        )
    narrowed = not item_filter.is_empty()
    include_excluded = browse.include_excluded or 'excluded' in item_filter.review_status
    # The cluster view's cut line: the cluster's members, best-scored first, paged like any sort.
    core_first = browse.order == 'core_first' and len(item_filter.cluster_uids) == 1
    if browse.order != 'default' and not core_first:
        ranked = await _computed_order(
            opensearch, session, item_filter, browse, limit, include_excluded
        )
        if ranked is not None:
            return ranked
    try:
        sort_id, _clause = parse_crop_sort(CORE_FIRST_SORT if core_first else browse.sort)
        wanted_filter = crop_filter(item_filter, browse)
        page = await crop_page(
            session,
            current_project_id(),
            wanted_filter,
            sort_id=sort_id,
            include_test=browse.include_test,
            include_excluded=include_excluded,
            cursor=cursor,
            limit=limit,
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except (FilterNotMovedError, SortNotMovedError) as exc:
        raise _not_moved(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _json(
        crops_page(
            total=page.counts.total.n,
            total_capped=page.counts.total.capped,
            total_unknown=page.counts.total.unknown,
            next_cursor=page.next_cursor,
            limit=limit,
            crops=serialize_records(page.records),
            sort_applied='core_first' if core_first else sort_id,
            narrowed=narrowed,
            hidden=page.counts.hidden_wire(),
            method='core_first' if core_first else None,
            n_pool=page.counts.total.n if core_first else None,
            n_unembedded=0 if core_first else None,
        )
    )


async def _computed_order(
    opensearch: Any,
    session: DbSessionDep,
    item_filter: Any,
    browse: Any,
    limit: int,
    include_excluded: bool,
) -> JSONResponse | None:
    """``order=outliers|diverse`` rank the matched pool in memory (they take the vectors from the
    search service until lane S6b moves them); ``None`` from the ranker falls back to the plain
    sort."""
    listing = await resolve_listing(opensearch, session, current_project_id(), item_filter, browse)
    try:
        n_pool = int(
            (await opensearch.count(index=items_index(), body={'query': listing.query_clause}))[
                'count'
            ]
        )
        ordered = await ordered_crops_page(
            opensearch,
            session,
            project_id=current_project_id(),
            include_test=browse.include_test,
            include_excluded=include_excluded,
            index=items_index(),
            order=browse.order,
            query_clause=listing.query_clause,
            cluster_uid=str(item_filter.cluster_uids[0])
            if len(item_filter.cluster_uids) == 1
            else None,
            item_filter=listing.item_filter,
            limit=limit,
            k=browse.k,
            n_pool=n_pool,
            fetch_items=crops_by_ids,
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except FilterNotMovedError as exc:
        raise _not_moved(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise server_error(503, 'opensearch unavailable', exc) from exc
    if ordered is None:
        return None
    try:
        ordered['hidden'] = await hidden_wire(
            session,
            current_project_id(),
            listing.item_filter,
            include_test=browse.include_test,
            include_excluded=include_excluded,
        )
    except FilterNotMovedError as exc:
        raise _not_moved(exc) from exc
    return _json(ordered)


@router.get('/crops/locate', response_model=None, responses={200: {'model': CropLocate}})
async def locate_crop(
    session: DbSessionDep,
    item_filter: ItemFilterQuery,
    browse: CropBrowseQuery,
    crop_id: Annotated[str, Query(description='The crop to find.')],
) -> dict[str, Any]:
    """Where ``crop_id`` sits in the list ``GET /crops`` serves for the same filters and sort.

    ``index`` is the 0-based position, ``index_capped`` when more than 10,000 items come before
    it; ``cursor_before`` starts a page at the crop (null for the first row) and ``cursor_after``
    resumes right after it, so a deep link loads one page whatever the depth. Not in the list:
    ``index`` and the cursors are null and ``reason`` is ``not_found`` (no such crop) or
    ``filtered_out``. The computed orders have no stable position and answer 400.
    """
    if browse.order != 'default':
        raise HTTPException(
            status_code=400, detail=f'cannot locate a crop under order={browse.order}'
        )
    out: dict[str, Any] = {
        'crop_id': crop_id,
        'in_view': False,
        'index': None,
        'total': 0,
        'total_capped': False,
        'total_unknown': False,
        'index_capped': False,
        'cursor_before': None,
        'cursor_after': None,
        'reason': None,
        'reason_message': None,
    }
    try:
        sort_id, _clause = parse_crop_sort(browse.sort)
        wanted_filter = crop_filter(item_filter, browse)
        wanted = _crop_uuid(crop_id)
        found = await crop_locate(
            session,
            current_project_id(),
            wanted_filter,
            sort_id=sort_id,
            include_test=browse.include_test,
            include_excluded=browse.include_excluded or 'excluded' in item_filter.review_status,
            crop_id=wanted,
        )
    except (FilterNotMovedError, SortNotMovedError) as exc:
        raise _not_moved(exc) from exc
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    totals = found.total.as_wire()
    if isinstance(found.where, Absent):
        message = (
            'No such crop.'
            if found.where.reason == 'not_found'
            else 'The crop is not in the current filtered view.'
        )
        return {**out, **totals, 'reason': found.where.reason, 'reason_message': message}
    return {**out, 'in_view': True, **found.where.as_capped_wire()}


@router.get('/crops/{crop_id}', response_model=None, responses={200: {'model': ItemDoc}})
async def get_crop(crop_id: str, session: DbSessionDep) -> dict[str, Any]:
    """Return the item by id, as stored now.

    Used by the labeler's review-queue "Back" path so the operator sees what was actually
    persisted (not a stale local snapshot). Same wire item as ``GET /crops`` and
    ``GET /review/{tab}``, with the whole capture block and the outlines of its boxes.
    """
    found = await crop_records_by_ids(
        session, current_project_id(), [_crop_uuid(crop_id)], with_masks=True
    )
    if not found:
        raise HTTPException(status_code=404, detail=f'crop not found: {crop_id}')
    return serialize_record_detail(found[0])
