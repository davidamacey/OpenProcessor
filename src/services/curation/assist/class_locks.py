"""Which items of a set have their class locked: the lock rule of an assist run and its apply.

A person's class, a validated import's class and a holdout item are locked
(``selection_reads.CLASS_LOCKED``, the columns of ``fold_locks.is_locked_class``); a person's box does
not lock the class. An assist chunk still asks the model about a locked item but writes no class opinion
for it; the explicit apply leaves a locked member alone. One statement over the folded state, read by
key (``item_state`` has no ``crop_id`` index, so wire ids become keys first through ``uq_items_crop_id``).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.queries.item_filter import FilterSql
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.selection_reads import CLASS_LOCKED, selection_crop_ids
from src.db.session import async_session_factory, project_tx
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    from collections.abc import Sequence


async def split_by_class_lock(crop_ids: Sequence[str]) -> tuple[list[str], list[str]]:
    """``(open, locked)`` wire ids among ``crop_ids``, each in input order. An id that names no item
    is in neither."""
    if not crop_ids:
        return [], []
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await item_keys_by_crop_id(session, project, crop_ids)
        if not keys:
            return [], []
        locked_ids = await selection_crop_ids(
            session,
            project,
            FilterSql(
                f's.item_key = ANY(:sel_keys) AND {CLASS_LOCKED}',
                {'sel_keys': sorted(keys.values()), 'sel_import': LABEL_IMPORT_CLASS_SOURCE},
            ),
            limit=len(keys),
        )
    locked = {to_wire(uuid.UUID(c)) for c in locked_ids}
    found = [c for c in dict.fromkeys(crop_ids) if c in keys]
    return [c for c in found if c not in locked], [c for c in found if c in locked]


__all__ = ['split_by_class_lock']
