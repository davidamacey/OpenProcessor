"""The cuts of one region-stage object, kept on its task.

The cuts themselves (:class:`~src.services.curation.item_cuts.ItemCuts`) live in ``src`` because the
text re-read job loads them too.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.services.curation.item_cuts import ItemCuts


if TYPE_CHECKING:
    from scripts.curation.worker.state import _ItemTask


def cuts_of(task: _ItemTask) -> ItemCuts:
    """The cuts of ``task``'s object, made on first use and kept on the task."""
    if task.cuts is None:
        task.cuts = ItemCuts(task.photo(), task.item_bbox_norm)
    return task.cuts


__all__ = ['cuts_of']
