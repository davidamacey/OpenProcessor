"""The class and key reads of the item pages.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import item_reads


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_class_ids_are_read_from_the_registry_of_the_project(library) -> None:
    conn, project = library
    st = await captured(lambda s: item_reads.class_ids_by_name(s, project), project)
    check(conn, st, project, count=1)


async def test_class_names_are_read_by_the_primary_key(library) -> None:
    conn, project = library
    st = await captured(lambda s: item_reads.class_names_of(s, project, [1, 2, 3]), project)
    check(conn, st, project, indexes=('pk_project_classes',), count=1)


async def test_crop_ids_are_turned_into_item_keys_by_the_unique_crop_index(library) -> None:
    conn, project = library
    crops = [
        r[0]
        for r in conn.execute(
            'SELECT crop_id FROM items WHERE project_id = %s LIMIT 50', (project,)
        )
    ]
    st = await captured(lambda s: item_reads.ids_to_item_keys(s, project, crops), project)
    check(conn, st, project, never_scanned=('items',), indexes=('uq_items_crop_id',), count=1)
