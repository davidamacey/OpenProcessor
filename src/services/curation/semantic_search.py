"""Semantic search over the items of a project: by text, by a stored vector, by a picture.

``GET /curation/projects/{project}/search/similar`` ranks items by similarity to the stored vector
of one crop (no encoder). ``GET /curation/projects/{project}/search/text``
(``src.routers.curation.search``) encodes a free-text query through the text tower of the model
behind the searched space (:class:`src.clients.pe_encoder.PEEncoder`, Triton only).

Every search runs against one *space* of the bound project's registry: the target's primary
space unless ``space`` names another live one. ``fuse`` adds more spaces and merges the
per-space rankings by reciprocal rank fusion (RRF); an item keeps the cosine ``semantic_score``
of the first space that found it, and ``score_space`` names that space. A query vector made in
another space than the one it searches is refused (``EmbeddingSpaceMismatchError``).

A query vector made by an encoder or the engine is made first; the database transaction opens
after (no session is held across the call, LANE_RULES 3.10). The filter is the item filter of the
record (:func:`src.db.queries.item_filter.item_filter_sql`) with the review-queue invariants a bare
search respects.

Gated end-to-end by ``OP_SEMANTIC_SEARCH_ENABLED`` (default on since #371, read with
``env_bool``); see ``search.py`` for the disabled-flag 400 response.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients.pe_encoder import _l2_normalize
from src.config.project_context import current_project_id, project_api_base, run_in_executor_bound
from src.core.logging import get_logger
from src.db.queries.item_filter import (
    PENDING_REVIEW,
    FilterSql,
    item_filter_sql,
    near_dups,
    refuse_pending,
    visibility_clauses,
)
from src.db.queries.item_filter.review import check_tab
from src.db.repos import vector_search
from src.db.repos.item_reads import resolve_scope
from src.db.repos.vectors import vector_literal
from src.db.session import project_tx
from src.domain.embedding_spaces import ResolvedSpace, Target
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.search_target import SearchTarget
from src.services.curation.image_facts import crop_thumbnail_url
from src.services.curation.semantic_search_run import (
    QueryVector,
    VectorFor,
    resolve_search_spaces,
    run_search,
)
from src.services.embedding_spaces.resolve import embedding_space
from src.services.embedding_spaces.text_towers import text_tower_for
from src.services.rejections import rejection
from src.utils.search_timing import search_span


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


logger = get_logger(__name__)


class SemanticSearchDisabledError(RuntimeError):
    """Raised by callers that check the flag themselves; not used inside
    this module (the router owns the 400 response) but exported for any
    future caller that wants a typed signal instead of an env re-check."""


@dataclass(frozen=True)
class SearchFilter:
    """A search's filter before the database is read: the item filter, the conjuncts that are not
    filter fields and their bound values."""

    item_filter: ItemFilter
    extra: tuple[str, ...]
    params: dict[str, object]


def _timestamp(value: str, name: str) -> str:
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f'{name} is not an ISO date or datetime: {value!r}') from exc
    return value


def _prepared(
    item_filter: ItemFilter | None,
    *,
    tab: str | None,
    cluster_uid: uuid.UUID | None,
    date_from: str | None,
    date_to: str | None,
    min_blur_ratio: float | None,
    hide_near_duplicates: bool,
    include_test: bool,
) -> SearchFilter:
    base = item_filter or ItemFilter()
    update: dict[str, Any] = {}
    if tab is not None:
        check_tab(tab)  # model_copy does not validate
        update['review_tab'] = tab
    if cluster_uid is not None:
        update['cluster_uids'] = [*base.cluster_uids, cluster_uid]
    if min_blur_ratio is not None:
        update['min_blur_ratio'] = max(min_blur_ratio, base.min_blur_ratio or 0.0)
    merged = base.model_copy(update=update)
    refuse_pending(merged)
    # With no tab a search keeps the review queue's invariants: validated, dismissed and excluded
    # items stay out; a tab names its own cohort.
    extra = [] if tab else [PENDING_REVIEW]
    extra.extend(visibility_clauses(include_test=include_test, include_excluded=True))
    if hide_near_duplicates:
        extra.append(near_dups.hidden_clause())
    params: dict[str, object] = {}
    if date_from is not None:
        extra.append('s.created_at >= CAST(:search_from AS timestamptz)')
        params['search_from'] = _timestamp(date_from, 'date_from')
    if date_to is not None:
        extra.append('s.created_at <= CAST(:search_to AS timestamptz)')
        params['search_to'] = _timestamp(date_to, 'date_to')
    return SearchFilter(merged, tuple(extra), params)


def prepare_filter(
    item_filter: ItemFilter | None,
    *,
    tab: str | None = None,
    cluster_uid: uuid.UUID | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    min_blur_ratio: float | None = None,
    hide_near_duplicates: bool = False,
    include_test: bool = False,
) -> SearchFilter:
    """The filter of a search from the request's fields, checked before any engine call; 400
    ``invalid_request`` for a malformed value or a filter whose family has not moved to the
    record yet (a search never ignores a predicate)."""
    try:
        return _prepared(
            item_filter,
            tab=tab,
            cluster_uid=cluster_uid,
            date_from=date_from,
            date_to=date_to,
            min_blur_ratio=min_blur_ratio,
            hide_near_duplicates=hide_near_duplicates,
            include_test=include_test,
        )
    except ValueError as exc:  # FilterNotMovedError is a ValueError
        raise rejection(400, 'invalid_request', str(exc)) from exc


async def search_where(
    session: AsyncSession,
    project_id: uuid.UUID,
    flt: SearchFilter,
    *,
    without_item: int | None = None,
) -> FilterSql:
    """The filter as SQL over ``item_state s``, for a session inside ``project_tx``.
    ``without_item`` drops one item (the query's own crop)."""
    with search_span('filter_build'):
        try:
            scope = await resolve_scope(session, project_id, flt.item_filter)
            sql = item_filter_sql(flt.item_filter, scope, extra=flt.extra)
        except ValueError as exc:
            raise rejection(400, 'invalid_request', str(exc)) from exc
    where, params = sql.where, {**sql.params, **flt.params}
    if without_item is not None:
        where = f'({where}) AND s.item_key <> :search_self'
        params['search_self'] = without_item
    return FilterSql(where, params)


async def text_vectors(
    pe_encoder: Any, executor: Any, query: str, spaces: Sequence[ResolvedSpace]
) -> dict[str, QueryVector]:
    """Encode ``query`` once per text model the spaces need, each with the tower of its own model
    (``pe_encoder`` for PE-Core's, the process's CLIP text tower for the CLIP model's), refusing (422) a space
    whose text model this API does not serve."""
    by_model: dict[str, tuple[Any, list[ResolvedSpace]]] = {}
    for space in spaces:
        tower = text_tower_for(space, pe_encoder)
        by_model.setdefault(tower.text_model, (tower, []))[1].append(space)

    loop = asyncio.get_running_loop()
    vectors: dict[str, QueryVector] = {}
    with search_span('encode'):
        for tower, group in by_model.values():
            rows = await run_in_executor_bound(loop, executor, tower.encode_text, [query])
            literal = vector_literal(_l2_normalize(np.asarray(rows, np.float32))[0].tolist())
            vectors.update({s.space_key: QueryVector(literal, s.space_key) for s in group})
    return vectors


def _empty_page(page: int, page_size: int, spaces: Sequence[ResolvedSpace]) -> dict[str, Any]:
    return {
        'items': [],
        'total': 0,
        'page': page,
        'page_size': page_size,
        'unembedded_in_scope': 0,
        'space': spaces[0].space_key,
        'fuse': [s.space_key for s in spaces[1:]],
    }


def lookup(vectors: dict[str, QueryVector]) -> VectorFor:
    """A ``vector_for`` over query vectors made before the transaction opened."""

    async def vector_for(space: ResolvedSpace) -> QueryVector:
        return vectors[space.space_key]

    return vector_for


async def semantic_text_search(
    *,
    session: AsyncSession,
    pe_encoder: Any,
    executor: Any,
    query: str,
    page: int,
    page_size: int,
    cluster_uid: uuid.UUID | None = None,
    tab: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    min_blur_ratio: float | None = None,
    hide_near_duplicates: bool = False,
    min_score: float | None = None,
    include_test: bool = False,
    item_filter: ItemFilter | None = None,
    target: SearchTarget = SearchTarget.ITEM,
    space_key: str | None = None,
    fuse: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one semantic text search and return ``{items, total, page, page_size, space, fuse}``.

    ``pe_encoder.encode_text`` is a blocking call (a synchronous Triton gRPC request) — it is
    **never** invoked inline on the event loop; the caller-supplied ``executor`` (the app's
    shared ``ThreadPoolExecutor``) runs it via ``loop.run_in_executor``. The transaction opens
    after the query is encoded.
    """
    project_id = current_project_id()
    spaces = await resolve_search_spaces(target, space_key, fuse)
    if not query or not query.strip():
        return _empty_page(page, page_size, spaces)
    flt = prepare_filter(
        item_filter,
        tab=tab,
        cluster_uid=cluster_uid,
        date_from=date_from,
        date_to=date_to,
        min_blur_ratio=min_blur_ratio,
        hide_near_duplicates=hide_near_duplicates,
        include_test=include_test,
    )
    vectors = await text_vectors(pe_encoder, executor, query, spaces)
    async with project_tx(session, project_id):
        where = await search_where(session, project_id, flt)
        return await run_search(
            session,
            project_id,
            spaces=spaces,
            vector_for=lookup(vectors),
            where=where,
            page=page,
            page_size=page_size,
            min_score=min_score,
            target=target,
        )


async def _source_space(box_id: str | None, space: ResolvedSpace) -> ResolvedSpace:
    """The space the stored query vector is read from: the same-keyed space of what the query
    names (the crop's item vector, or the box's vector with ``box_id``)."""
    return await embedding_space(Target.ITEM if box_id is None else Target.BOX, space.space_key)


async def semantic_similar_search(
    *,
    session: AsyncSession,
    crop_id: str,
    page: int,
    page_size: int,
    box_id: str | None = None,
    target: SearchTarget = SearchTarget.ITEM,
    exclude_self: bool = True,
    cluster_uid: uuid.UUID | None = None,
    tab: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    min_blur_ratio: float | None = None,
    hide_near_duplicates: bool = False,
    min_score: float | None = None,
    include_test: bool = False,
    item_filter: ItemFilter | None = None,
    space_key: str | None = None,
    fuse: Sequence[str] = (),
) -> dict[str, Any]:
    """Rank items by similarity to the stored vector of ``crop_id`` (same page and filters
    as :func:`semantic_text_search`; nothing is encoded).

    With ``box_id`` the query vector is that box's stored vector instead of the crop's. The
    vector of each searched space is the one stored under that space's key. Refuses 404
    ``not_found`` for a crop the bound project lacks (``box_not_found`` for a box it lacks) and
    409 ``crop_not_embedded`` (``box_not_embedded``) for one without a vector in a searched
    space, so a missing source never reads as "no neighbours".

    ``exclude_self`` drops the source crop; with ``box_id`` on ``target=box`` it drops only the
    source box, so the crop's other boxes can still match.
    """
    project_id = current_project_id()
    spaces = await resolve_search_spaces(target, space_key, fuse)
    sources = {s.space_key: await _source_space(box_id, s) for s in spaces}
    flt = prepare_filter(
        item_filter,
        tab=tab,
        cluster_uid=cluster_uid,
        date_from=date_from,
        date_to=date_to,
        min_blur_ratio=min_blur_ratio,
        hide_near_duplicates=hide_near_duplicates,
        include_test=include_test,
    )
    try:
        crop = to_uuid(crop_id)
    except WireIdError as exc:
        raise rejection(404, 'not_found', f"no crop '{crop_id}' in this project") from exc
    async with project_tx(session, project_id):
        with search_span('source_vector'):
            subject = await vector_search.subject_of(session, project_id, crop, box_id)
        if subject is None:
            raise rejection(404, 'not_found', f"no crop '{crop_id}' in this project")
        if box_id is not None and subject.box_key is None:
            raise rejection(404, 'box_not_found', f"no box '{box_id}' on crop '{crop_id}'")
        subject_key = subject.item_key if subject.box_key is None else subject.box_key

        async def vector_for(space: ResolvedSpace) -> QueryVector:
            source = sources[space.space_key]
            stored = await vector_search.stored_vector(session, source.vector_table, subject_key)
            if stored is None and box_id is not None:
                raise rejection(
                    409, 'box_not_embedded', f'box {box_id} of crop {crop_id} has no vector'
                )
            if stored is None:
                raise rejection(409, 'crop_not_embedded', f'crop {crop_id} has no vector')
            return QueryVector(stored, source.space_key)

        own_box = exclude_self and box_id is not None and target is SearchTarget.BOX
        where = await search_where(
            session,
            project_id,
            flt,
            without_item=subject.item_key if exclude_self and not own_box else None,
        )
        page_of = await run_search(
            session,
            project_id,
            spaces=spaces,
            vector_for=vector_for,
            where=where,
            page=page,
            page_size=page_size,
            min_score=min_score,
            target=target,
            excluded_key=subject.box_key if own_box else None,
        )
    source = crop_thumbnail_url(project_api_base(), crop_id, subject.cache_key, subject.revision)
    return {**page_of, 'source_thumbnail_url': source}


__all__ = ['SemanticSearchDisabledError', 'semantic_similar_search', 'semantic_text_search']
