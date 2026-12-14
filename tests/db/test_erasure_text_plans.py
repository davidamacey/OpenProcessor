"""Deleting a chunk of a plate-text table.

Each statement is captured from the function that sends it (``_site_plans.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plans import LIBRARY_SEED, captured, check, library

from src.db.repos import erasure_text


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_a_chunk_of_a_text_table_is_deleted_in_key_order_by_the_project_index(
    library,
) -> None:
    conn, project = library
    st = await captured(
        lambda s: erasure_text.delete_text_chunk(
            s, project, 'still_box_texts', 'still_box_key', 500
        ),
        project,
    )
    check(conn, st, project, count=1)
