"""Computed member orders for ``GET /crops`` (``order=outliers|core_first|diverse``).

Split out of the crops router (LOC ceiling). Each order ranks the pool
the request's filters matched (the vectors and the members are the record's), pages the ranked
ids, and reads those items from the record. ``None`` means "fall back to the
request's plain ``sort``" (pool too large, no embeddings, feature off).

``core_first`` is the cluster view's cut-line order: members the partition scored best against
their cluster first. It is the ``cluster_score:desc`` sort of the record (:data:`CORE_FIRST_SORT`,
paged by cursor like any sort) and the route reads it, not this module. ``outliers`` and
``diverse`` rank the matched pool in memory, so they serve one bounded page of at most ``limit``
items and no cursor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter import item_filter_sql, visibility_clauses
from src.db.session import project_tx
from src.services.curation.clustering.outliers import compute_centroid_distances, max_members
from src.services.curation.crop_browse import crops_page
from src.services.curation.crop_listing import crop_records_by_wire_ids
from src.services.curation.detections_summary import suggested_embed_request
from src.services.curation.diverse_order import compute_diverse_order, diverse_enabled, inline_max
from src.services.curation.list_counts import list_total
from src.services.curation.region_text_search import resolve_item_scope
from src.services.curation.selection.pool_fetch import (
    PoolQuery,
    PoolSpaceError,
    item_space,
    pool_count,
)
from src.services.curation.wire import serialize_records


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter


CORE_FIRST_SORT = 'cluster_score:desc'


def _embed_suggestion(item_filter: ItemFilter, n_unembedded: int) -> dict[str, Any] | None:
    """The embed request for the items an ordering could not rank (none when
    every item in the pool has a vector). Reads never embed: the client POSTs it."""
    if n_unembedded <= 0:
        return None
    request = suggested_embed_request(item_filter)
    return None if request is None else request.model_dump(mode='json')


async def _rank(
    session: AsyncSession,
    project_id: uuid.UUID,
    item_filter: ItemFilter,
    *,
    order: str,
    cluster_uid: str | None,
    include_test: bool,
    include_excluded: bool,
    k: int | None,
) -> tuple[list[str], int, int] | None:
    """``(ranked wire ids, items in the pool, items of the pool with a vector)``, or ``None`` when
    the order cannot rank this pool (feature off, too large, no item space, no cluster)."""
    if order == 'outliers' and cluster_uid is not None:
        cap = max_members()
    elif order == 'diverse' and diverse_enabled():
        cap = inline_max()
    else:
        return None
    extra = visibility_clauses(include_test=include_test, include_excluded=include_excluded)
    try:
        async with project_tx(session, project_id):
            scope = await resolve_item_scope(session, project_id, item_filter)
            where = item_filter_sql(item_filter, scope, extra=extra)
            total = await list_total(
                session,
                project_id,
                item_filter,
                scope,
                where,
                include_test=include_test,
                include_excluded=include_excluded,
            )
            query = PoolQuery(await item_space(session, project_id), where)
            n_embedded = await pool_count(session, project_id, query, cap=cap + 1)
            if n_embedded > cap:
                return None
            if order == 'outliers':
                distances = await compute_centroid_distances(
                    session, project_id, where, current_count=n_embedded
                )
                if distances is None:
                    return None
                ranked = sorted(distances, key=lambda i: (-distances[i], i))
            else:
                diverse = await compute_diverse_order(
                    session, project_id, where, current_count=n_embedded, k=k
                )
                if diverse is None:
                    return None
                ranked = diverse
    except PoolSpaceError:
        return None
    return ranked, total.n, n_embedded


async def ordered_crops_page(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    include_test: bool,
    include_excluded: bool,
    order: str,
    cluster_uid: str | None,
    item_filter: ItemFilter,
    limit: int,
    k: int | None,
) -> dict[str, Any] | None:
    """The ``crops_page`` envelope for a computed order, or ``None``."""
    ranked = await _rank(
        session,
        project_id,
        item_filter,
        order=order,
        cluster_uid=cluster_uid,
        include_test=include_test,
        include_excluded=include_excluded,
        k=k,
    )
    if ranked is None:
        return None
    ids, n_pool, n_embedded = ranked
    records = await crop_records_by_wire_ids(session, project_id, ids[:limit])
    return crops_page(
        total=len(ids),
        next_cursor=None,
        limit=limit,
        crops=serialize_records(records),
        sort_applied=order,
        method=order,
        n_pool=n_pool,
        n_unembedded=max(0, n_pool - n_embedded),
        suggested_reprocess=_embed_suggestion(item_filter, n_pool - n_embedded),
    )


__all__ = ['CORE_FIRST_SORT', 'ordered_crops_page']
