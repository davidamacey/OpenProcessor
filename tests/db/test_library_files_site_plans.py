"""The members of a photo: capture reads, file upserts and orphans.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills; no plan reads a large table in
full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import library_files


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_capture_times_are_read_by_the_primary_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'photo_key', 'photos', 100)
    st = await captured(lambda s: library_files.taken_local_of(s, keys), project)
    check(
        conn, st, project, never_scanned=('photo_capture',), indexes=('pk_photo_capture',), count=1
    )


async def test_the_content_identifiers_are_read_by_the_primary_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'photo_key', 'photos', 100)
    st = await captured(lambda s: library_files.content_identifiers_of(s, keys), project)
    check(
        conn, st, project, never_scanned=('photo_capture',), indexes=('pk_photo_capture',), count=1
    )


async def test_photo_files_are_upserted_in_one_statement(library) -> None:
    conn, project = library
    keys = some(conn, project, 'photo_key', 'photos', 50)
    rows = [library_files.NewPhotoFile(k, 'sidecar', f'sidecar/plan/{k}', 10) for k in keys]
    st = await captured(lambda s: library_files.upsert_photo_files(s, project, rows), project)
    check(conn, st, project, never_scanned=('photo_files',), count=1)


async def test_orphans_are_inserted_deleted_and_paged_by_key(library) -> None:
    conn, project = library
    rows = [library_files.NewOrphan('sidecar', f'orphan/plan/{n}', 10) for n in range(50)]
    inserted = await captured(lambda s: library_files.insert_orphans(s, project, rows), project)
    check(conn, inserted, project, never_scanned=('orphan_files',), count=1)
    deleted = await captured(
        lambda s: library_files.delete_orphans(s, project, [r.storage_key for r in rows]), project
    )
    check(
        conn,
        deleted,
        project,
        never_scanned=('orphan_files',),
        indexes=('uq_orphan_files_storage_key',),
        count=1,
    )
    paged = await captured(lambda s: library_files.orphans_page(s, project, 0, 500), project)
    check(
        conn,
        paged,
        project,
        never_scanned=('orphan_files',),
        indexes=('uq_orphan_files_storage_key',),
        count=1,
    )
