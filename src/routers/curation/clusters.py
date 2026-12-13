"""Curation router sub-module — cluster cards, facets, representatives."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import HTTPException, Query

from src.core.db_session import DbSessionDep
from src.db.queries.item_filter import FilterNotMovedError
from src.domain.item_filter import ItemFilter
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._item_filter_params import ItemFilterQuery
from src.schemas.curation.clusters import (
    ClusterCard,
    ClusterFacets,
    ClusterListResponse,
    ClusterRepresentativesPage,
)
from src.services.curation.cluster_cards import (
    ClusterListParams,
    ClusterSortId,
    RepresentativesParams,
    ValidationFilter,
    attach_display_nos,
    list_cluster_cards,
    representatives_page,
)
from src.services.curation.cluster_empty_state import (
    empty_reason,
    has_card_filters,
    read_partition_state,
)
from src.services.curation.cluster_facets import cluster_facets
from src.services.curation.list_cursor import CursorError


@router.get('/clusters', response_model=None, responses={200: {'model': ClusterListResponse}})
async def list_clusters(
    session: DbSessionDep,
    item_filter: ItemFilterQuery,
    per_cluster: int = Query(4, ge=0, le=10, description='Representative crops per cluster'),
    max_clusters: int = Query(
        1000,
        ge=1,
        le=10000,
        description='Clusters the read returns; `truncated` says when it was cut here.',
    ),
    # Primary-subject grid filters: every card stat (size, reps)
    # reflects only crops passing these.
    min_blur_ratio: float | None = Query(None, ge=0.0),
    class_source: str | None = Query(None),
    sort: ClusterSortId = Query('size_desc', description='Order of the served cards.'),
    dominant_class: list[str] | None = Query(None, description='Dominant class name, repeatable.'),
    detector_class: list[str] | None = Query(
        None, description="The detector's top class in the cluster, repeatable."
    ),
    min_size: int | None = Query(None, ge=0),
    max_size: int | None = Query(None, ge=0),
    validation_state: ValidationFilter | None = Query(None),
    flag: list[str] | None = Query(None, description='Cards carrying any of these flags.'),
    needs_review: bool | None = Query(
        None, description='True: cards with members in the review queue; false: those without.'
    ),
    # Representatives are fetched only for this page of the served (filtered,
    # sorted) card list; every card up to max_clusters is still returned, with
    # an empty ``representatives`` list outside the page.
    offset: int = Query(0, ge=0, description='Offset into the served cards for representatives'),
    limit: int = Query(50, ge=1, le=500, description='Cards to compute representatives for'),
) -> ClusterListResponse:
    """Authoritative per-cluster card list for the labeler.

    The cards come from the serving partition's summaries (size, validation, dominant class,
    label agreement, detector agreement and confidence, per-tab review counts), counted over the
    matching members when an item filter is set; the server then applies the card filters and the
    ``sort`` and sets the quality ``flags``. ``truncated`` is true when the read returned
    ``max_clusters`` clusters: the list may then be incomplete. A review tab the store has not
    counted for a cluster is left out of its ``review_counts``. While a run's summaries are being
    written the answer is ``filling: true`` with no cards. Frozen test-holdout and excluded items
    are never counted.
    """
    try:
        gate = ItemFilter(
            **item_filter.model_dump(exclude_defaults=True),
            min_blur_ratio=min_blur_ratio,
            class_source=class_source,
        )
        params = ClusterListParams(
            item_filter=gate,
            per_cluster=per_cluster,
            max_clusters=max_clusters,
            offset=offset,
            limit=limit,
            sort=sort,
            dominant_class=tuple(dominant_class or ()),
            detector_class=tuple(detector_class or ()),
            min_size=min_size,
            max_size=max_size,
            validation_state=validation_state,
            flags=tuple(flag or ()),
            needs_review=needs_review,
        )
        response = await list_cluster_cards(session, params)
    except (FilterNotMovedError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await attach_display_nos(session, response['items'])
    state = await read_partition_state(session)
    response['pending_partition'] = state.pending
    response['empty_reason'], response['empty_message'] = empty_reason(
        state,
        total=response['total'],
        filtered=has_card_filters(gate.is_empty(), params),
        filling=response['filling'],
    )
    return response


@router.get(
    '/clusters/{cluster_uid}/facets',
    response_model=None,
    responses={200: {'model': ClusterFacets}},
)
async def cluster_facets_endpoint(cluster_uid: uuid.UUID, session: DbSessionDep) -> ClusterFacets:
    """Counts of one cluster's members by detector class, class source, validation,
    review tab and detector confidence, for filter chips. Each count is the ``total`` of
    the filtered ``GET /crops`` call named in :class:`ClusterFacets`. A cluster with no
    members answers zeros."""
    return await cluster_facets(session, cluster_uid)


_REPRESENTATIVES_MAX_CLUSTERS = 1000


@router.get(
    '/clusters/representatives',
    response_model=None,
    responses={200: {'model': ClusterRepresentativesPage}},
)
async def cluster_representatives(
    session: DbSessionDep,
    per_cluster: int = Query(4, ge=1, le=10, description='Top crops per cluster'),
    max_clusters: int = Query(200, ge=1, le=_REPRESENTATIVES_MAX_CLUSTERS),
    class_id: int | None = Query(None, description='Restrict to clusters containing this class'),
    cursor: CursorQ = None,
) -> dict[str, Any]:
    """Return up to ``per_cluster`` representative crop_ids per cluster, one page.

    The clusters of the serving partition are listed by live size, largest first, and the page
    is the next ``max_clusters`` of that list after ``cursor``; their representatives are read in one
    statement. Only clusters in that page appear as keys in the response; call again with its
    ``next_cursor`` for the next page (``null`` on the last); a cursor that is not one this route
    served is 400 ``cursor_invalid``. When ``class_id`` is set only the clusters holding a
    live member of that class are listed. Excluded items and the frozen holdout never surface
    as representatives.
    """
    try:
        out, next_cursor = await representatives_page(
            session,
            RepresentativesParams(
                per_cluster=per_cluster, max_clusters=max_clusters, class_id=class_id, cursor=cursor
            ),
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    return {
        'clusters': out,
        'count': len(out),
        'next_cursor': next_cursor,
        'max_clusters': max_clusters,
    }


# Registered after the literal ``/clusters/representatives``: a path parameter would take it.
@router.get('/clusters/{cluster_uid}', response_model=None, responses={200: {'model': ClusterCard}})
async def get_cluster_card(
    cluster_uid: uuid.UUID,
    session: DbSessionDep,
    per_cluster: int = Query(4, ge=0, le=10, description='Representative crops'),
) -> ClusterCard:
    """The served card of one cluster: the item shape of ``GET /clusters`` with its
    ``representatives``. 404 ``cluster_not_found`` when the serving partition has no such
    cluster, or none of its members is workable (frozen test holdout and excluded items are
    never counted). 409 ``partition_filling`` while the serving partition's summaries are
    being written."""
    response = await list_cluster_cards(
        session,
        ClusterListParams(
            per_cluster=per_cluster, max_clusters=1, cluster_uid=cluster_uid, limit=1
        ),
    )
    if response['filling']:
        raise HTTPException(
            status_code=409,
            detail={
                'error': 'partition_filling',
                'message': 'the serving partition is still being counted; try again shortly',
            },
        )
    if not response['items']:
        raise HTTPException(
            status_code=404,
            detail={
                'error': 'cluster_not_found',
                'message': f'cluster {cluster_uid} is not in the serving partition, '
                'or has no workable members',
            },
        )
    await attach_display_nos(session, response['items'])
    return response['items'][0]
