"""The identity reads and deletes of items.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import items


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_items_of_photos_are_read_by_the_photo_index(library) -> None:
    conn, project = library
    keys = some(conn, project, 'photo_key', 'photos', 50)
    st = await captured(lambda s: items.item_keys_of_photos(s, keys), project)
    check(conn, st, project, never_scanned=BIG, indexes=('ix_items_photo_key',), count=1)


async def test_the_state_rebuild_walks_the_item_key_in_pages(library) -> None:
    conn, project = library
    st = await captured(lambda s: items.item_keys_after(s, 0, 1000, 10**9), project)
    check(conn, st, project, never_scanned=BIG, indexes=('pk_items',), count=1)


async def test_the_photos_of_items_are_read_by_the_primary_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'item_key', 'items', 50)
    st = await captured(lambda s: items.photo_keys_of_items(s, keys), project)
    check(conn, st, project, never_scanned=BIG, indexes=('pk_items',), count=1)


async def test_deleting_items_is_by_the_primary_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'item_key', 'items', 50)
    st = await captured(lambda s: items.delete_items(s, keys), project)
    check(conn, st[:1], project, never_scanned=BIG)


async def test_the_parent_class_scope_probes_the_item_state_and_detections_by_key(library) -> None:
    conn, project = library
    from sqlalchemy import select

    from src.db.models.items import ItemRegionResult

    scope = items.in_parent_classes(project, ['car', 'truck'])
    statement = (
        select(ItemRegionResult.item_key)
        .where(ItemRegionResult.project_id == project, scope)
        .limit(100)
    )
    st = await captured(lambda s: s.execute(statement), project)
    check(conn, st, project, never_scanned=BIG, count=1)
