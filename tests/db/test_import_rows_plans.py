"""Deleting the rows an import wrote.

Each statement is captured from the function that sends it (``_site_plans.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import uuid

import pytest
from _site_plans import LIBRARY_SEED, captured, check, library, some

from src.db.repos import import_rows


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_rows_of_an_import_are_deleted_by_item_key_in_four_tables(library) -> None:
    conn, project = library
    keys = some(conn, project, 'item_key', 'items', 50)
    st = await captured(lambda s: import_rows.delete_import_rows(s, uuid.uuid4(), keys), project)
    check(
        conn,
        st,
        project,
        never_scanned=('detections', 'region_boxes', 'class_opinions', 'item_notes'),
        count=4,
    )
