"""The served reasons an item's box or a region box is locked, as one string each. The lock flags
themselves are computed on the folded state (:mod:`src.domain.fold_locks`); a person may always
move, resize or delete a box a person drew or edited, so human geometry locks automated writers
but not the editor."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.region_boxes import is_human_owned


if TYPE_CHECKING:
    from src.domain.region_boxes import RegionBox

LABEL_HUMAN = 'Set by a person'
LABEL_DELETED = 'Deleted by a person'
LABEL_IMPORT = 'Set by an import'
LABEL_HOLDOUT = 'In the test holdout'


def region_box_lock_label(box: RegionBox, *, locked: bool) -> str | None:
    """The served reason a region box is locked (``locked`` is ``is_locked_box``)."""
    if not locked:
        return None
    return LABEL_HUMAN if is_human_owned(box) else LABEL_IMPORT
