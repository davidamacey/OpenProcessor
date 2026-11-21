"""The boxes of a chunk's items as the record holds them, read in one short session.

A box answer is asked about the box as it is now and written back only when the box is still the
one the model was shown (``verify``: under the item locks, :func:`~src.services.curation.region_verify.plan_verify`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project_id
from src.db.repos.region_fp_rows import ItemBoxRow, item_box_rows
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from collections.abc import Sequence


async def read_item_boxes(item_keys: Sequence[int]) -> dict[int, list[ItemBoxRow]]:
    """``{item_key: boxes}`` of the items, boxes in box-id order (one statement by ``box_state``'s
    item key)."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        rows = await item_box_rows(session, list(item_keys))
    out: dict[int, list[ItemBoxRow]] = {}
    for row in rows:
        out.setdefault(row.item_key, []).append(row)
    return out


__all__ = ['read_item_boxes']
