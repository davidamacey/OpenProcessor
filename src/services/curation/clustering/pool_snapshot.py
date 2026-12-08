"""The pool a ``cluster_run`` fits: one statement per read, sorted by its key.

Items: every embedded item that is not confidently labelled, validated or shelved
(:func:`src.db.queries.cluster_pool.residual_pool_where`; a run re-clusters the whole pool and
identities are carried over by member overlap). Region boxes: the proposed or accepted, vectored
boxes of the box stream. A run writes memberships by subject key, so its pools are keyed by item key
or box key; the residual fetch keys the item pool by wire id. The vector table is the one the project's primary space of the
target names, never an environment value. Both reads run inside the caller's ``project_tx``; a read
is one ``COPY`` (:mod:`src.db.repos.vector_stream`), so the pool does not move while writers run.
The fit depends on the set, not on the arrival order, so the result is sorted by key.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.db.queries.cluster_pool import residual_pool_where
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.vector_stream import stream_box_vectors, stream_item_vectors
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from sqlalchemy.ext.asyncio import AsyncSession

GOOD_BOX_STATES: tuple[str, ...] = ('proposed', 'accepted')


def _in_key_order[K: (str, int)](
    keys: list[K], blocks: list[np.ndarray]
) -> tuple[list[K], np.ndarray]:
    if not keys:
        return [], np.zeros((0, 0), dtype=np.float32)
    matrix = np.concatenate(blocks)
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return [keys[i] for i in order], matrix[order]


async def _item_pool(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    exclude_holdout: bool,
    on_rows: Callable[[int], None] | None,
) -> tuple[list[int], list[str], list[np.ndarray]]:
    space = await get_primary_space(session, project_id, Target.ITEM)
    if space is None:
        msg = 'the project has no primary item embedding space'
        raise LookupError(msg)
    pool = residual_pool_where(exclude_holdout=exclude_holdout)
    keys: list[int] = []
    ids: list[str] = []
    blocks: list[np.ndarray] = []
    async for block in stream_item_vectors(
        session,
        project_id,
        table=space.vector_table,
        dim=space.dim,
        where=pool.where,
        params=pool.params,
    ):
        keys.extend(block.keys)
        ids.extend(to_wire(c) for c in block.crop_ids)
        blocks.append(block.matrix)
        if on_rows is not None:
            on_rows(len(keys))
    return keys, ids, blocks


async def snapshot_items(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    exclude_holdout: bool = False,
    on_rows: Callable[[int], None] | None = None,
) -> tuple[list[str], np.ndarray]:
    """``(item wire ids, vectors)`` of the pool, sorted by id. ``on_rows(n_so_far)`` runs after each
    block (progress and cancel checks); an exception from it ends the read. Raises
    :class:`LookupError` when the project has no primary item space."""
    _keys, ids, blocks = await _item_pool(
        session, project_id, exclude_holdout=exclude_holdout, on_rows=on_rows
    )
    return _in_key_order(ids, blocks)


async def snapshot_item_keys(
    session: AsyncSession, project_id: uuid.UUID
) -> tuple[list[int], np.ndarray]:
    """``(item keys, vectors)`` of the same pool, sorted by key: what a cluster run fits. Raises
    :class:`LookupError` when the project has no primary item space."""
    keys, _ids, blocks = await _item_pool(session, project_id, exclude_holdout=False, on_rows=None)
    return _in_key_order(keys, blocks)


async def snapshot_boxes(
    session: AsyncSession, project_id: uuid.UUID
) -> tuple[list[int], np.ndarray]:
    """``(box keys, vectors)`` of the good boxes with a current vector, sorted by key.
    Raises :class:`LookupError` when the project has no primary box space."""
    space = await get_primary_space(session, project_id, Target.BOX)
    if space is None:
        msg = 'the project has no primary box embedding space'
        raise LookupError(msg)
    keys: list[int] = []
    blocks: list[np.ndarray] = []
    async for block in stream_box_vectors(
        session,
        project_id,
        table=space.vector_table,
        dim=space.dim,
        states=GOOD_BOX_STATES,
    ):
        keys.extend(block.keys)
        blocks.append(block.matrix)
    return _in_key_order(keys, blocks)
