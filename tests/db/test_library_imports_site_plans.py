"""The import items: the ensure statement and the lock read.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import library_imports


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_ensuring_import_items_inserts_the_rows_in_one_statement(library) -> None:
    conn, project = library
    keys = some(conn, project, 'photo_key', 'photos', 50)
    rows = [{'s': 'photo', 'r': f'plan-{k}', 'photo_key': k, 'entity_key': None} for k in keys]
    st = await captured(
        lambda s: s.execute(
            library_imports.ENSURE_SQL, {'project': project, 'source': 'immich', 'rows': rows}
        ),
        project,
    )
    check(conn, st, project, never_scanned=('library_import_items',), count=1)


async def test_locking_the_items_reads_them_by_their_unique_key(library) -> None:
    conn, project = library
    keys = [('photo', f'plan-{n}') for n in range(50)]
    st = await captured(lambda s: library_imports.lock_items(s, project, 'immich', keys), project)
    check(
        conn,
        st,
        project,
        never_scanned=('library_import_items',),
        indexes=('pk_library_import_items',),
        count=1,
    )


async def test_moving_items_to_another_photo_finds_them_by_their_unique_key(library) -> None:
    conn, project = library
    photo = some(conn, project, 'photo_key', 'photos', 1)[0]
    rows = [{'s': 'photo', 'r': f'plan-{n}', 'k': photo} for n in range(50)]
    st = await captured(
        lambda s: s.execute(
            library_imports.REPOINT_SQL, {'project': project, 'source': 'phone', 'rows': rows}
        ),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('library_import_items',),
        indexes=('pk_library_import_items',),
        count=1,
    )
