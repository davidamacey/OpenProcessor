"""Drawing a face and undoing it.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import uuid

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import faces_drawn


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_a_drawn_face_is_one_insert_and_its_undo_deletes_by_primary_key(library) -> None:
    conn, project = library
    photo = some(conn, project, 'photo_key', 'photos', 1)[0]
    drawn = faces_drawn.DrawnFace(
        uuid.uuid4(), photo, [0.1, 0.1, 0.4, 0.4], None, None, None, None, 40
    )

    async def call(session):
        analyser = await faces_drawn.drawn_analyser(session)
        key = await faces_drawn.insert_face(session, project, analyser, drawn)
        assert await faces_drawn.delete_face(session, project, key)

    st = await captured(call, project)
    check(
        conn,
        [s for s in st if s.text.lstrip().startswith('INSERT INTO faces')],
        project,
        never_scanned=('faces',),
        count=1,
    )
    deletes = [s for s in st if s.text.lstrip().startswith('DELETE FROM faces ')]
    check(conn, deletes, project, never_scanned=('faces',), indexes=('pk_faces',), count=1)
