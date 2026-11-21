"""The embedding pool of the selection overlay.

The diverse selection reads its pool from the record: the vectors of the primary item space
(:mod:`src.db.repos.vector_stream`, one ``COPY`` statement, so one snapshot) of the items a
:class:`~src.services.curation.selection.scope.PoolScope` keeps. :func:`open_pool`, :func:`pool_count`
and :func:`fetch_pool` run inside the caller's ``project_tx``; the router's synchronous path and
:mod:`selection.job`'s queued path use the same functions. Lives in ``selection/`` (not the select
router) because a router module must not be a dependency of a service module.

:func:`fetch_pool_embeddings` is the earlier read of the search engine's items index. It stays only
for the two readers that have not moved to the record (``diverse_order``, ``embedding_viz``) and goes
with the last of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.vector_search import count_filtered
from src.db.repos.vector_stream import stream_item_vectors
from src.db.repos.vectors import missing_vector_tables
from src.db.vector_names import lock_key_of
from src.domain.embedding_spaces import Target
from src.services.curation.clustering.vector_read import read_vectors
from src.services.curation.selection.scope import pool_where


if TYPE_CHECKING:
    import uuid

    from opensearchpy import AsyncOpenSearch
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql
    from src.db.repos.embedding_spaces import SpaceRow
    from src.services.curation.selection.scope import PoolScope


class PoolSpaceError(LookupError):
    """The project has no primary item space with a vector table to select from."""


@dataclass(frozen=True)
class PoolQuery:
    """What a pool read needs: the primary item space and the scope as SQL."""

    space: SpaceRow
    where: FilterSql


@dataclass(frozen=True)
class PoolRead:
    """``ids`` are the items' wire ids, one row of ``matrix`` each; ``truncated`` is true when the
    scope holds more than the cap (``ids`` and ``matrix`` are then empty)."""

    ids: list[str]
    matrix: np.ndarray
    truncated: bool


async def item_space(session: AsyncSession, project_id: uuid.UUID) -> SpaceRow:
    """The project's primary item space. Raises :class:`PoolSpaceError` when there is none or its
    vector table is missing."""
    space = await get_primary_space(session, project_id, Target.ITEM)
    if space is None:
        msg = 'the project has no primary item embedding space to select from'
        raise PoolSpaceError(msg)
    if await missing_vector_tables(session, lock_key_of(space.vector_table), [space]):
        msg = f'the vector table of space {space.space_key!r} does not exist yet'
        raise PoolSpaceError(msg)
    return space


async def open_pool(session: AsyncSession, project_id: uuid.UUID, scope: PoolScope) -> PoolQuery:
    """The pool's space and filter. Raises :class:`PoolSpaceError` when the project has no primary
    item space or its table is missing, and ``ValueError`` for a malformed filter."""
    space = await item_space(session, project_id)
    return PoolQuery(space, await pool_where(session, project_id, scope))


async def pool_count(
    session: AsyncSession, project_id: uuid.UUID, query: PoolQuery, *, cap: int
) -> int:
    """How many items of the scope have a vector, counting at most ``cap``."""
    return await count_filtered(
        session,
        project_id,
        target=Target.ITEM,
        table=query.space.vector_table,
        where=query.where.where,
        params=query.where.params,
        cap=cap,
    )


async def fetch_pool(
    session: AsyncSession, project_id: uuid.UUID, query: PoolQuery, *, cap: int
) -> PoolRead:
    """Every vector of the scope in one statement, in item-key order. A scope larger than ``cap``
    is reported as ``truncated`` after ``cap + 1`` rows, never answered from a partial pool."""
    ids: list[str] = []
    blocks: list[np.ndarray] = []
    async for block in stream_item_vectors(
        session,
        project_id,
        table=query.space.vector_table,
        dim=query.space.dim,
        where=query.where.where,
        params=query.where.params,
        limit=cap + 1,
    ):
        ids.extend(str(c) for c in block.crop_ids)
        blocks.append(block.matrix)
    if len(ids) > cap:
        return PoolRead([], np.zeros((0, 0), dtype=np.float32), True)
    matrix = np.concatenate(blocks) if blocks else np.zeros((0, query.space.dim), dtype=np.float32)
    return PoolRead(ids, matrix, False)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Defensive re-normalization — the stored vector is unit-norm,
    but ``compute_uniqueness``/``compute_outlier_order`` both re-normalize
    before using dot products as cosine similarity, so this mirrors that
    same "be safe" convention rather than trusting storage invariants."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(xf, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return xf / norms


async def fetch_pool_embeddings(
    client: AsyncOpenSearch,
    index: str,
    query: dict[str, Any],
    *,
    cap: int,
    embedding_field: str,
) -> tuple[list[str], np.ndarray, bool]:
    """Read ``query``'s matches, collecting ``crop_id`` + ``embedding_field``.

    Stops reading as soon as more than ``cap``
    docs have been seen, mirroring ``compute_outlier_order``'s
    too-large-for-interactive-request behavior. Returns
    ``(ids, embeddings, truncated)`` — when ``truncated`` is ``True``,
    ``embeddings`` is an empty ``(0, 0)`` array (the caller should not use
    it; a truncated pool means "give up on this cap", not "here's a
    partial answer").
    """
    # Count first — a pool far past `cap` should never pay for a
    # scroll (even a break-early one) just to discover it's too large.
    count_resp = await client.count(index=index, body={'query': query})
    if int((count_resp or {}).get('count', 0)) > cap:
        return [], np.zeros((0, 0), dtype=np.float32), True

    read = await read_vectors(client, index=index, field=embedding_field, query=query, max_rows=cap)
    return read.ids, read.matrix, read.truncated


__all__ = [
    'PoolQuery',
    'PoolRead',
    'PoolSpaceError',
    'fetch_pool',
    'fetch_pool_embeddings',
    'l2_normalize',
    'open_pool',
    'pool_count',
]
