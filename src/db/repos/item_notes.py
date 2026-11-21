"""Notes an import leaves on an item (``item_notes``, 15a section 2.3).

The wire ``proposal_chain`` of an item is its ``proposal`` rows. The table is append-only, so the
write skips a note the import already left on the item: a chunk replayed after a crash adds
nothing twice. Every function takes a session inside ``project_tx`` and never commits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from src.db.models.items import ItemNote
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class NewNote:
    item_key: int
    kind: str
    analyser_id: int
    import_id: uuid.UUID | None
    """``None`` for a note a combine copies: import undo selects by import id, so it never matches."""
    body: Any


async def add_import_notes(
    session: AsyncSession, project_id: uuid.UUID, notes: Sequence[NewNote]
) -> int:
    """Store the notes the import has not left yet (same item, kind and import); the count stored.

    The read leads with ``item_key`` (the table's item index) and is one statement per call."""
    if not notes:
        return 0
    held = await session.execute(
        select(ItemNote.item_key, ItemNote.kind, ItemNote.import_id).where(
            any_of(ItemNote.item_key, sorted({n.item_key for n in notes})),
            ItemNote.import_id.is_not(None),
        )
    )
    have = {(r.item_key, r.kind, r.import_id) for r in held}
    fresh = [n for n in notes if (n.item_key, n.kind, n.import_id) not in have]
    session.add_all(
        ItemNote(
            project_id=project_id,
            item_key=n.item_key,
            kind=n.kind,
            analyser_id=n.analyser_id,
            import_id=n.import_id,
            body=n.body,
        )
        for n in fresh
    )
    await session.flush()
    return len(fresh)
