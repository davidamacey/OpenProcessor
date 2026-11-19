"""The legacy edit-history restore that the box-geometry undo still uses.

Lane S2a-i step 4 rewrites ``item_geometry`` on claims and deletes this module with it.
"""

from __future__ import annotations

from typing import Any

from src.services.curation.edit_history import (
    EDIT_HISTORY_FIELD,
    EditKind,
    find_edit_undo,
    record_edit,
    restore_edit_state,
)
from src.utils.timeutil import now_iso


def edit_undo_update(current: dict[str, Any], kind: EditKind, writer: str) -> dict[str, Any] | None:
    """The update restoring the state before the latest un-undone ``kind`` edit of ``current``
    (and recording the replaced state, ``restorable=False``); ``None`` when there is none."""
    entry = find_edit_undo(current.get(EDIT_HISTORY_FIELD), kind)
    if entry is None:
        return None
    history = record_edit(current, kind=kind, writer=writer, restorable=False)
    return {
        **restore_edit_state(entry, kind, current=current),
        EDIT_HISTORY_FIELD: history,
        'updated_at': now_iso(),
    }
