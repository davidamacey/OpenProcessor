"""Computed member orders for ``GET /crops`` (``order=outliers|core_first|diverse``).

Split out of the crops router (LOC ceiling). Each order ranks the pool
the request's filters matched, pages the ranked ids, and hydrates them
through the caller's ``fetch_items``. ``None`` means "fall back to the
request's plain ``sort``" (pool too large, no embeddings, feature off).

``core_first`` is the cluster view's cut-line order: members the partition scored best against
their cluster first. It is the ``cluster_score:desc`` sort of the record (:data:`CORE_FIRST_SORT`,
paged by cursor like any sort) and the route reads it, not this module. ``outliers`` and
``diverse`` rank the matched pool in memory, so they serve one bounded page of at most ``limit``
items and no cursor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.queries.item_filter import visibility_clauses
from src.db.session import project_tx
from src.services.curation.crop_browse import crops_page, embedding_pool_query_and_count
from src.services.curation.detections_summary import suggested_embed_request
from src.services.curation.selection.pool_fetch import PoolSpaceError
from src.services.curation.selection.scope import PoolScope, pool_where
from src.services.embedding_spaces.readers import item_vector_field


if TYPE_CHECKING:
    import uuid
    from collections.abc import Awaitable, Callable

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


async def ordered_crops_page(
    opensearch: Any,
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    include_test: bool,
    include_excluded: bool,
    index: str,
    order: str,
    query_clause: dict[str, Any],
    cluster_uid: str | None,
    item_filter: ItemFilter,
    limit: int,
    k: int | None,
    n_pool: int,
    fetch_items: Callable[[Any, list[str]], Awaitable[list[dict[str, Any]]]],
) -> dict[str, Any] | None:
    """The ``crops_page`` envelope for a computed order, or ``None``."""
    if order == 'outliers' and cluster_uid is not None:
        from src.services.curation.clustering.outliers import compute_centroid_distances

        # Pool query + exact count scoped to the embedding-bearing subset.
        vector_field = await item_vector_field()
        pool_query, pool_count = await embedding_pool_query_and_count(
            opensearch, index, query_clause, vector_field
        )
        scope = PoolScope(
            item_filter,
            tuple(visibility_clauses(include_test=include_test, include_excluded=include_excluded)),
        )
        try:
            async with project_tx(session, project_id):
                distances = await compute_centroid_distances(
                    session,
                    project_id,
                    await pool_where(session, project_id, scope),
                    current_count=pool_count,
                )
        except PoolSpaceError:
            return None
        if distances is None:
            return None
        ranked = sorted(distances, key=lambda i: (-distances[i], i))
        items = await fetch_items(opensearch, ranked[:limit])
        return crops_page(
            total=len(ranked),
            next_cursor=None,
            limit=limit,
            crops=items,
            sort_applied=order,
            method=order,
            n_pool=n_pool,
            n_unembedded=max(0, n_pool - pool_count),
            suggested_reprocess=_embed_suggestion(item_filter, n_pool - pool_count),
        )

    if order == 'diverse':
        from src.services.curation.diverse_order import compute_diverse_order

        vector_field = await item_vector_field()
        pool_query, pool_count = await embedding_pool_query_and_count(
            opensearch, index, query_clause, vector_field
        )
        diverse_ids = await compute_diverse_order(
            opensearch,
            index,
            pool_query,
            embedding_field=vector_field,
            current_count=pool_count,
            k=k,
        )
        if diverse_ids is None:
            return None
        items = await fetch_items(opensearch, diverse_ids[:limit])
        return crops_page(
            total=len(diverse_ids),
            next_cursor=None,
            limit=limit,
            crops=items,
            sort_applied=order,
            method='diverse',
            n_pool=n_pool,
            n_unembedded=max(0, n_pool - pool_count),
            suggested_reprocess=_embed_suggestion(item_filter, n_pool - pool_count),
        )
    return None


__all__ = ['CORE_FIRST_SORT', 'ordered_crops_page']
