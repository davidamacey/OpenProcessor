"""Run a semantic search over one or several spaces: the filtered vector search, fusion, the wire page.

The building blocks :mod:`src.services.curation.semantic_search` composes with its filters and its
query sources (text, a stored vector, a picture): the search of each space
(:func:`src.services.vector_index.search.search_space`, refusing a query vector made in another
space), reciprocal rank fusion (RRF) and the wire page, hydrated from the record.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.db.repos.item_records import load_item_records
from src.domain.embedding_spaces import ResolvedSpace, Target, require_query_space
from src.schemas.curation.search_target import SearchTarget
from src.services.curation import project_features
from src.services.curation.wire import serialize_records
from src.services.embedding_spaces.resolve import embedding_space
from src.services.vector_index.search import search_space
from src.utils.search_timing import search_span


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql
    from src.db.repos.vector_search import Hit


# The constant of reciprocal rank fusion: a hit at rank r in one list adds 1 / (RRF_RANK_CONSTANT
# + r). 60 is the value of the original method (Cormack, Clarke and Buettcher, SIGIR 2009)
# and the default of the common search engines' RRF rankers.
RRF_RANK_CONSTANT = 60

# How deep a search reads, whatever the page: the ranked list is cut to the page in Python, so the
# depth must cover through the end of the requested page.
MAX_K = 2000

_REGISTRY_TARGET = {SearchTarget.ITEM: Target.ITEM, SearchTarget.BOX: Target.BOX}


@dataclass(frozen=True)
class QueryVector:
    """A query vector in pgvector's text form and the key of the space it was made in (an
    encoder's model, or the space a stored vector was read from)."""

    literal: str
    space_key: str


VectorFor = Callable[[ResolvedSpace], Awaitable[QueryVector]]


async def resolve_search_spaces(
    target: SearchTarget, space_key: str | None, fuse: Sequence[str]
) -> list[ResolvedSpace]:
    """The searched space (the target's primary unless ``space_key`` names another live one),
    then the live spaces to fuse in; 404 ``embedding_space_not_found`` for an unknown key."""
    registry_target = _REGISTRY_TARGET[target]
    primary = await embedding_space(registry_target, space_key)
    others = [
        await embedding_space(registry_target, key)
        for key in dict.fromkeys(fuse)
        if key != primary.space_key
    ]
    return [primary, *others]


def rrf_merge(ranked: Sequence[tuple[ResolvedSpace, list[Hit]]]) -> list[tuple[Hit, ResolvedSpace]]:
    """Reciprocal rank fusion of per-space rankings: ``(hit, space of the hit)``, best fused score
    first. An item keeps the hit of the first list that has it; ties break on the item key."""
    fused: dict[int, float] = {}
    first: dict[int, tuple[Hit, ResolvedSpace]] = {}
    for space, hits in ranked:
        for rank, hit in enumerate(hits, start=1):
            fused[hit.item_key] = fused.get(hit.item_key, 0.0) + 1.0 / (RRF_RANK_CONSTANT + rank)
            first.setdefault(hit.item_key, (hit, space))
    return [first[key] for key in sorted(fused, key=lambda k: (-fused[k], k))]


async def _wire_items(
    session: AsyncSession, page: Sequence[tuple[Hit, ResolvedSpace]], target: SearchTarget
) -> list[dict[str, Any]]:
    """The page's items from the record (one read for the page), each with its score and, for a
    box search, the box that matched."""
    records = await load_item_records(session, [hit.item_key for hit, _space in page])
    by_key = dict(
        zip(
            (r.item_key for r in records),
            serialize_records(records, probe_floor=await project_features.probe_floor()),
            strict=True,
        )
    )
    items: list[dict[str, Any]] = []
    for hit, space in page:
        item = by_key.get(hit.item_key)
        if item is None:  # the item was deleted since the search read it
            continue
        item = {**item, 'semantic_score': hit.score, 'score_space': space.space_key}
        if target is SearchTarget.BOX:
            item['matched_box_id'] = hit.box_id
            item['matched_box_stale'] = hit.stale
        items.append(item)
    return items


async def run_search(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    spaces: Sequence[ResolvedSpace],
    vector_for: VectorFor,
    where: FilterSql,
    page: int,
    page_size: int,
    min_score: float | None,
    target: SearchTarget,
    excluded_key: int | None = None,
) -> dict[str, Any]:
    """Search ``spaces`` (the first is the searched space, the rest are fused in by RRF) and
    return the wire page.

    ``session`` is inside ``project_tx``; ``vector_for`` made or read each query vector, and a
    vector made before the transaction opened is the caller's business (no session is held across
    an engine call). ``excluded_key`` is the query's own box key when a box is the query of a box
    search. ``total`` counts the ranked hits within the depth, as the old ``k`` did."""
    depth = min(MAX_K, page * page_size)
    per_space: list[tuple[ResolvedSpace, list[Hit]]] = []
    unembedded = 0
    with search_span('knn_page'):
        for number, space in enumerate(spaces):
            vector = await vector_for(space)
            require_query_space(space, vector.space_key)
            found = await search_space(
                session,
                project_id,
                space,
                vector.literal,
                where,
                depth=depth,
                excluded_key=excluded_key,
                count_missing=number == 0,
            )
            if number == 0:
                unembedded = found.unembedded
            hits = [h for h in found.hits if min_score is None or h.score >= min_score]
            per_space.append((space, hits))
    if len(spaces) == 1:
        ranked = [(hit, spaces[0]) for hit in per_space[0][1]]
    else:
        ranked = rrf_merge(per_space)
    start = (page - 1) * page_size
    with search_span('hydrate'):
        items = await _wire_items(session, ranked[start : start + page_size], target)
    return {
        'items': items,
        'total': len(ranked),
        'page': page,
        'page_size': page_size,
        'unembedded_in_scope': unembedded,
        'space': spaces[0].space_key,
        'fuse': [s.space_key for s in spaces[1:]],
    }
