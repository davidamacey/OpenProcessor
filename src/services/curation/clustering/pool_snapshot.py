"""The pool a ``cluster_run`` fits: one point-in-time read, keyed and sorted by item key.

Items: every embedded item that is not confidently labelled, validated or shelved (a run
re-clusters the whole pool and identities are carried over by member overlap). Region boxes: the
proposed or accepted, vectored boxes (``vector_stream.stream_box_vectors``), keyed ``crop_id:box_id``.
The vector field is the one the embedding registry resolved for the project, never an env value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.curation_accessors import items_index
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.vector_stream import stream_box_vectors
from src.domain.embedding_spaces import Target
from src.domain.embedding_state import embedded_clause
from src.domain.ingest_class_sources import confident_class_sources
from src.services.curation.clustering.vector_read import read_vectors


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from opensearchpy import AsyncOpenSearch
    from sqlalchemy.ext.asyncio import AsyncSession

BOX_KEY_SEPARATOR = ':'
GOOD_BOX_STATES: tuple[str, ...] = ('proposed', 'accepted')


def item_pool_query(vector_field: str, extra_must: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    return {
        'bool': {
            'filter': [embedded_clause(vector_field), *extra_must],
            'must_not': [
                {'term': {'class_validated': True}},
                {'terms': {'class_source': list(confident_class_sources())}},
                {'term': {'class_excluded': True}},
            ],
        }
    }


async def snapshot_items(
    client: AsyncOpenSearch, vector_field: str, extra_must: Sequence[dict[str, Any]] = ()
) -> tuple[list[str], np.ndarray]:
    """``(item ids, vectors)`` sorted by id, from one point in time (``read_vectors``)."""
    read = await read_vectors(
        client,
        index=items_index(),
        field=vector_field,
        query=item_pool_query(vector_field, extra_must),
    )
    return read.ids, read.matrix


async def snapshot_boxes(
    session: AsyncSession, project_id: uuid.UUID
) -> tuple[list[str], np.ndarray]:
    """``(crop_id:box_id keys, vectors)`` of the good boxes with a current vector, sorted by key.
    The session is inside ``project_tx``; the read is one statement, so one snapshot. Raises
    :class:`LookupError` when the project has no primary box space."""
    space = await get_primary_space(session, project_id, Target.BOX)
    if space is None:
        msg = 'the project has no primary box embedding space'
        raise LookupError(msg)
    keys: list[str] = []
    blocks: list[np.ndarray] = []
    async for block in stream_box_vectors(
        session,
        project_id,
        table=space.vector_table,
        dim=space.dim,
        states=GOOD_BOX_STATES,
    ):
        keys.extend(
            f'{crop_id}{BOX_KEY_SEPARATOR}{box_id}'
            for crop_id, box_id in zip(block.crop_ids, block.box_ids, strict=True)
        )
        blocks.append(block.matrix)
    if not keys:
        return [], np.zeros((0, 0), dtype=np.float32)
    matrix = np.concatenate(blocks)
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return [keys[i] for i in order], matrix[order]
