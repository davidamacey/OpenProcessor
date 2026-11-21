"""What the VLM may be asked about, read from the record (15b rows 48 and 49).

Fragments over ``item_state s`` that every VLM work selector shares (the label batch, the VLM worker,
auto-label), and the statements that use them. The session is inside ``project_tx``. The lock rule is
the class half of the item lock (``selection_reads.CLASS_LOCKED``): a person's class, a validated
import's class and a holdout item are never sent to the model; a person's box does not lock the class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.queries.item_filter import FilterSql
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.selection_reads import CLASS_LOCKED, selection_crop_ids
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


def sendable_where(keys: Sequence[int]) -> FilterSql:
    """The items among ``keys`` a VLM class answer may be asked for: not excluded, class not locked
    (``item_state`` primary key through ``item_key = ANY``)."""
    return FilterSql(
        f's.item_key = ANY(:sel_keys) AND NOT s.excluded AND NOT {CLASS_LOCKED}',
        {'sel_keys': sorted(keys), 'sel_import': LABEL_IMPORT_CLASS_SOURCE},
    )


async def sendable_crop_ids(
    session: AsyncSession, project_id: uuid.UUID, crop_ids: Sequence[str]
) -> list[str]:
    """The wire ids among ``crop_ids`` that may be sent to the VLM, in id order. The ids become keys
    once (``uq_items_crop_id``: ``item_state`` has no ``crop_id`` index), then the keys are filtered
    on the state row: a locked, holdout or excluded item, or one that no longer exists, is left out."""
    keys = await item_keys_by_crop_id(session, project_id, crop_ids)
    if not keys:
        return []
    return await selection_crop_ids(
        session, project_id, sendable_where(list(keys.values())), limit=len(keys)
    )
