"""The region false-positive matcher's rows on the record.

The vectors come from the box stream of ``vector_stream`` (15b P11): the false-positive boxes for the
centroids, and the candidate pool (accepted boxes) for the matches. The candidate pool leaves out what
a person or an import owns (item held out, item verified by a person, box a person made or rejected or
typed, box an import wrote and not a mere suggestion: the predicates of ``box_is_locked``), because a
suggestion for those is noise. The pull's write is a *machine* verdict: ``region_boxes`` rows with the
state ``false_positive`` under the matcher's own analyser. The fold puts every claim of a person above
every machine result, so a person's accepted box stays accepted whatever this writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from src.config.region_rejection import REJECT_REASON_HUMAN
from src.config.region_source import CANDIDATE_IMPORT
from src.db.models.boxes import RegionBox
from src.db.models.item_state import BoxStateRow
from src.db.models.items import ItemRegionResult
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.upserts import any_of
from src.db.repos.vector_stream import stream_box_vectors
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.vector_stream import BoxVectorBlock

HUMAN = 'human'
CANDIDATE_WHERE = (
    'NOT s.holdout AND s.region_verifier IS DISTINCT FROM :fp_human '
    'AND bs.source IS DISTINCT FROM :fp_human '
    'AND bs.rejection_reason IS DISTINCT FROM :fp_human_reason '
    'AND bs.text_source IS DISTINCT FROM :fp_human '
    'AND NOT (bs.source IS NOT DISTINCT FROM :fp_import AND bs.state <> :fp_proposed)'
)
"""Conjuncts over ``item_state s`` and ``box_state bs`` of the candidate pool."""
CANDIDATE_PARAMS: dict[str, Any] = {
    'fp_human': HUMAN,
    'fp_human_reason': REJECT_REASON_HUMAN,
    'fp_import': CANDIDATE_IMPORT,
    'fp_proposed': 'proposed',
}


class NoBoxSpaceError(LookupError):
    """The project has no primary box embedding space: it has no box vector to read."""


async def box_vector_blocks(
    session: AsyncSession, project_id: uuid.UUID, *, states: Sequence[str], candidates: bool = False
) -> AsyncIterator[BoxVectorBlock]:
    """The current box vectors in ``states`` in blocks, box-key order, one statement (one snapshot);
    with ``candidates`` only the boxes the matcher may suggest (:data:`CANDIDATE_WHERE`)."""
    space = await get_primary_space(session, project_id, Target.BOX)
    if space is None:
        raise NoBoxSpaceError('the project has no primary box embedding space')
    async for block in stream_box_vectors(
        session,
        project_id,
        table=space.vector_table,
        dim=space.dim,
        states=states,
        where=CANDIDATE_WHERE if candidates else '',
        params=CANDIDATE_PARAMS if candidates else None,
    ):
        yield block


@dataclass(frozen=True)
class ItemBoxRow:
    """One box of an item as the fold holds it (``box_state``), with the machine row behind it
    (``region_seq`` and ``import_id`` are ``None`` for a box no machine row stands behind) and the
    analyser of the item's region result (``None``: the item has no region result)."""

    item_key: int
    box_key: int | None
    box_id: str
    state: str
    bbox: tuple[float, ...]
    region_seq: int | None
    imported: bool
    result_analyser_id: int | None


async def item_keys_of_boxes(session: AsyncSession, box_keys: Sequence[int]) -> list[int]:
    """The items the boxes belong to, ascending (``box_state`` by ``ix_box_state_box_key``)."""
    rows = await session.execute(
        select(BoxStateRow.item_key).where(any_of(BoxStateRow.box_key, box_keys)).distinct()
    )
    return sorted(r.item_key for r in rows)


async def item_box_rows(session: AsyncSession, item_keys: Sequence[int]) -> list[ItemBoxRow]:
    """Every box of the items, in item and box-id order, with its machine row and the item's region
    result analyser: the one read a verdict is planned from (call it under the item locks)."""
    rows = await session.execute(
        select(
            BoxStateRow.item_key,
            BoxStateRow.box_key,
            BoxStateRow.box_id,
            BoxStateRow.state,
            BoxStateRow.bbox,
            RegionBox.region_seq,
            RegionBox.import_id,
            ItemRegionResult.analyser_id,
        )
        .select_from(BoxStateRow)
        .outerjoin(RegionBox, RegionBox.box_key == BoxStateRow.box_key)
        .outerjoin(ItemRegionResult, ItemRegionResult.item_key == BoxStateRow.item_key)
        .where(any_of(BoxStateRow.item_key, item_keys))
        .order_by(BoxStateRow.item_key, BoxStateRow.box_id)
    )
    return [
        ItemBoxRow(
            r.item_key,
            r.box_key,
            r.box_id,
            r.state,
            tuple(r.bbox),
            r.region_seq,
            r.import_id is not None,
            r.analyser_id,
        )
        for r in rows
    ]
