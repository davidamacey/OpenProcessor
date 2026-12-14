"""Storing the notes an import leaves.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import item_notes


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_notes_held_are_read_by_the_item_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'item_key', 'items', 50)
    notes = [item_notes.NewNote(k, 'proposal', 1, None, 'x') for k in keys]
    st = await captured(lambda s: item_notes.add_import_notes(s, project, notes), project)
    check(conn, st[:1], project, never_scanned=('item_notes',), indexes=('ix_item_notes_item_key',))
