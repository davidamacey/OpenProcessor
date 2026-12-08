"""One filtered vector search over one space: count, pick the path, read (15a section 6.4).

The caller opens the transaction (``project_tx``) after the query vector is made, so no session is
held across the engine call. The filter is an ``item_state`` predicate (``FilterSql``); the search
counts what it keeps, capped, and :func:`~src.services.vector_index.paths.choose_path` picks the
exact read, the prefiltered vchordrq scan or the plain one, with the probes sized from the index's lists. A box space ranks boxes; the answer keeps each item's best box. A frame
space (the library's) ranks photos: its filter is a ``photo_state`` predicate over alias ``s`` and a
hit's ``item_key`` is the ``photo_key``. A face space ranks faces: a hit's ``item_key`` is the ``face_key``
and the faces of a trashed photo are never in it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import vector_search
from src.domain.embedding_spaces import Target
from src.services.vector_index.paths import PLAIN_MIN_ROWS, SearchPath, choose_path, scan_settings


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql
    from src.db.repos.vector_search import Hit
    from src.domain.embedding_spaces import ResolvedSpace

#: A box search reads this many boxes per wanted item, because several boxes of one item can fill the
#: top and each item shows once (the old nested ``k`` factor).
BOX_CANDIDATE_FACTOR = 5
MAX_BOX_CANDIDATES = 2_000
#: The count of in-scope items a space cannot search stops here; the wire value is a lower bound at it.
UNEMBEDDED_CAP = 10_000


@dataclass(frozen=True)
class SpaceHits:
    """The ranked items of one space (best first, at most ``depth``), the path that read them and the
    in-scope subjects the space has no vector for (at most :data:`UNEMBEDDED_CAP`)."""

    hits: list[Hit]
    path: SearchPath | None
    unembedded: int


def best_per_item(hits: list[Hit], depth: int) -> list[Hit]:
    """The first (nearest) hit of each item of a distance-ordered list, at most ``depth`` of them."""
    seen: set[int] = set()
    kept: list[Hit] = []
    for hit in hits:
        if hit.item_key in seen:
            continue
        seen.add(hit.item_key)
        kept.append(hit)
        if len(kept) == depth:
            break
    return kept


async def search_space(
    session: AsyncSession,
    project_id: uuid.UUID,
    space: ResolvedSpace,
    vector: str,
    where: FilterSql,
    *,
    depth: int,
    excluded_key: int | None = None,
    count_missing: bool = True,
) -> SpaceHits:
    """The ``depth`` nearest items of ``space`` to ``vector`` among the rows ``where`` keeps.

    ``excluded_key`` is the query's own subject (an ``item_key`` for an item space, a ``photo_key``
    for a frame space, a ``face_key`` for a face space, a ``box_key`` for a box space). A space with no row in scope answers no hits without a search.
    ``count_missing`` is off for a space whose unembedded count nobody reads (a fused space)."""
    target = space.target
    wanted = (
        min(MAX_BOX_CANDIDATES, BOX_CANDIDATE_FACTOR * depth) if target is Target.BOX else depth
    )
    kept = await vector_search.count_filtered(
        session,
        project_id,
        target=target,
        table=space.vector_table,
        where=where.where,
        params=where.params,
        cap=PLAIN_MIN_ROWS + 1,
    )
    unembedded = 0
    if count_missing:
        unembedded = await vector_search.count_unembedded(
            session,
            project_id,
            target=target,
            table=space.vector_table,
            where=where.where,
            params=where.params,
            cap=UNEMBEDDED_CAP,
        )
    if kept == 0:
        return SpaceHits([], None, unembedded)
    path = choose_path(kept)
    lists = None
    if path is not SearchPath.EXACT:
        lists = await vector_search.index_lists(session, space.vector_table)
        if lists is None:  # no valid index yet (the space is filling or rebuilding its first one)
            path = SearchPath.EXACT

    async def read(fn: vector_search.Reader, **extra: bool) -> list[Hit]:
        return await fn(
            session,
            project_id,
            target=target,
            table=space.vector_table,
            vector=vector,
            where=where.where,
            params=where.params,
            excluded_key=excluded_key,
            limit=wanted,
            **extra,
        )

    if path is SearchPath.EXACT or lists is None:
        rows = await read(vector_search.search_exact)
    else:
        await vector_search.apply_scan_settings(
            session, scan_settings(path, wanted, kept=kept, lists=lists)
        )
        prefilter = path is SearchPath.PREFILTER
        # rows come back approximately in order (vchordrq docs, "Approximate ordering"): sort them
        rows = sorted(
            await read(vector_search.search_indexed, prefilter=prefilter),
            key=lambda hit: hit.distance,
        )
        if prefilter and len(rows) < min(wanted, kept):
            # the probed lists held fewer survivors than asked for: the exact read is bounded by the cap
            rows = await read(vector_search.search_exact)
            path = SearchPath.EXACT
    ranked = best_per_item(rows, depth) if target is Target.BOX else rows
    return SpaceHits(ranked[:depth], path, unembedded)


async def apply_plain_settings(session: AsyncSession, table: str, depth: int) -> bool:
    """Set the plain scan settings of ``table``'s index for the transaction (the near-duplicate kNN
    reads); ``False`` when the table has no valid index yet."""
    lists = await vector_search.index_lists(session, table)
    if lists is None:
        return False
    await vector_search.apply_scan_settings(
        session, scan_settings(SearchPath.PLAIN, depth, kept=PLAIN_MIN_ROWS + 1, lists=lists)
    )
    return True
