"""The face reads: keys by wire id and the references of face keys.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import faces


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_face_keys_are_read_by_the_unique_wire_id(library) -> None:
    conn, project = library
    ids = [
        r[0].hex
        for r in conn.execute(
            'SELECT face_id FROM faces WHERE project_id = %s LIMIT 20', (project,)
        )
    ]
    st = await captured(lambda s: faces.face_keys_by_id(s, project, ids), project)
    check(conn, st, project, never_scanned=('faces',), indexes=('uq_faces_face_id',), count=1)


async def test_face_references_are_read_by_the_primary_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'face_key', 'faces', 20)
    st = await captured(lambda s: faces.face_refs(s, keys), project)
    check(conn, st, project, never_scanned=('faces',), indexes=('pk_faces',), count=1)


async def test_the_faces_of_photos_are_deleted_through_the_photo_key_index(library) -> None:
    """A workspace's edited photo replaces its faces (card F7a): the keys are found by ``ix_faces_photo_key``, held in key order and deleted by key."""
    conn, project = library
    keys = some(conn, project, 'photo_key', 'photos', 20)
    st = await captured(lambda s: faces.delete_faces_of_photos(s, project, keys), project)
    check(conn, st, project, never_scanned=('faces',), indexes=('ix_faces_photo_key',))
