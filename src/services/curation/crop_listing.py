"""Query building for ``GET /crops``: the filter clauses, the search body and
the ordered-id fetch. Kept out of the router so it stays a thin HTTP layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.curation_accessors import items_index
from src.domain.item_filter import ItemFilter
from src.services.curation.crop_browse import parse_crop_sort
from src.services.curation.item_filter import item_filter_clauses, visibility_clauses
from src.services.curation.list_cursor import page_body
from src.services.curation.wire import item_list_source_excludes, serialize_items
from src.services.embedding_spaces.readers import item_state_fields, vector_source_excludes


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.image_join import ImageJoin
    from src.services.embedding_spaces.readers import WriteFields

MAX_IDS = 500


@dataclass(frozen=True)
class CropListQuery:
    """The parsed ``GET /crops`` query: sort clause, the merged filter and
    the OpenSearch ``query`` clause built from it."""

    sort_id: str
    sort_clause: list[dict[str, Any]]
    item_filter: ItemFilter
    query_clause: dict[str, Any]
    filter_clauses: list[dict[str, Any]]
    """The clauses of the item filter alone, without the visibility clauses."""
    image_join: ImageJoin | None = None
    """The image-level join the area, location and group predicates resolved to."""


def build_crop_list_query(
    *,
    embedding: WriteFields,
    sort: str | None,
    item_filter_params: dict[str, Any],
    route_params: dict[str, Any],
    include_test: bool,
    include_excluded: bool,
    image_join: ImageJoin | None = None,
) -> CropListQuery:
    """Merge the shared filter with the route's own params into one query.

    Raises ``ValueError`` for a bad ``sort`` or filter value.
    """
    sort_id, sort_clause = parse_crop_sort(sort)
    # The route's own params join the shared filter; one builder reads them all.
    flt = ItemFilter(
        **item_filter_params,
        **{k: v for k, v in route_params.items() if v is not None},
    )
    # Every clause is a pure predicate (term/exists/range/must_not), none
    # scores, so all of it lives in filter context, not must.
    filter_clauses = item_filter_clauses(flt, embedding=embedding, image_join=image_join)
    filt = [
        *filter_clauses,
        *visibility_clauses(
            include_test=include_test,
            include_excluded=include_excluded or 'excluded' in flt.review_status,
        ),
    ]
    bool_q: dict[str, Any] = {}
    if filt:
        bool_q['filter'] = filt
    query_clause: dict[str, Any] = {'bool': bool_q} if bool_q else {'match_all': {}}
    return CropListQuery(
        sort_id=sort_id,
        sort_clause=sort_clause,
        item_filter=flt,
        query_clause=query_clause,
        filter_clauses=filter_clauses,
        image_join=image_join,
    )


def crop_list_body(
    query: CropListQuery,
    *,
    cursor: str | None,
    limit: int,
    vector_excludes: Sequence[str],
    count_total: bool = True,
) -> dict[str, Any]:
    """The search body for one page of ``query``.

    Raises :class:`~src.services.curation.list_cursor.CursorError` for a cursor of another sort."""
    return page_body(
        {
            'query': query.query_clause,
            # Exact total (not the default 10k cap) so the labeler shows real queue sizes, counted
            # on the page that has to report it; later pages carry it in their cursor.
            'track_total_hits': count_total,
            # Never ship the 1024-d embedding vectors or class_id_history
            # to the card grid (history is undo-only).
            '_source': {'excludes': item_list_source_excludes(vector_excludes)},
        },
        sort=query.sort_clause,
        # crop_id is a mapped keyword equal to _id; sorting on _id would need fielddata, which
        # these indexes disable. Last, so ties on the sort key never repeat or skip a row.
        tiebreak='crop_id',
        cursor=cursor,
        sort_id=query.sort_id,
        limit=limit,
    )


async def crops_by_ids(opensearch: Any, ids: list[str]) -> list[dict[str, Any]]:
    """mget item docs preserving the supplied id order (drops missing)."""
    if not ids:
        return []
    resp = await opensearch.mget(
        index=items_index(),
        body={'ids': ids},
        _source_excludes=item_list_source_excludes(await vector_source_excludes()),
    )
    state_fields = await item_state_fields()
    return serialize_items(
        [
            (d.get('_id', ''), d.get('_source') or {})
            for d in (resp.get('docs') or [])
            if d.get('found')
        ],
        state_fields=state_fields,
    )
