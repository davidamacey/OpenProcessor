"""The result rows an import wrote, and their delete (undo of an import, 15a section 3.5).

Every row an import writes carries its ``import_id`` (detections of the ``import`` analyser, the
``region_boxes`` of a suggestion, the ``class_opinions`` of ``import_suggestion``, the proposal
``item_notes``); each table has a partial index on the column, so a delete by import and item set
reads that index. The functions run inside the caller's ``project_tx`` and never commit.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from sqlalchemy import delete

from src.db.models.boxes import RegionBox
from src.db.models.items import ClassOpinion, Detection, ItemNote
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclasses.dataclass(frozen=True)
class DeletedImportRows:
    detections: int = 0
    boxes: int = 0
    opinions: int = 0
    notes: int = 0


async def delete_import_rows(
    session: AsyncSession, import_id: uuid.UUID, item_keys: Sequence[int]
) -> DeletedImportRows:
    """Delete the import's rows on ``item_keys`` (the items of one page of its photos). The caller
    holds the photo locks; it folds the items afterwards (``attach``), which deletes the items
    that kept neither a detection nor a live asserting claim."""
    wanted = sorted(set(item_keys))
    if not wanted:
        return DeletedImportRows()
    counts: list[int] = []
    for model in (ClassOpinion, ItemNote, RegionBox, Detection):
        result = await session.execute(
            delete(model).where(model.import_id == import_id, any_of(model.item_key, wanted))
        )
        counts.append(int(result.rowcount or 0))  # type: ignore[attr-defined]  # a DML result
    opinions, notes, boxes, detections = counts
    return DeletedImportRows(detections, boxes, opinions, notes)


__all__ = ['DeletedImportRows', 'delete_import_rows']
