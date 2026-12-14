"""The map reads of the library: the grid of cells and the counts with their extent.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, view
from sqlalchemy import text

from src.db.repos import library_map_reads


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_map_grid_reads_the_located_photos_of_the_project(library) -> None:
    conn, project = library
    where, params = view(project)
    st = await captured(
        lambda s: library_map_reads.map_grid(
            s, project, where, params, zoom=8, box=None, coarse=False, with_pin=True, cells=5000
        ),
        project,
    )
    check(conn, st, project, never_scanned=('photos',), count=1)


async def test_the_counts_and_extent_are_one_pass_over_the_visible_photos(library) -> None:
    conn, project = library
    where, params = view(project)
    st = await captured(lambda s: library_map_reads.counts_and_extent(s, where, params), project)
    check(conn, st, project, never_scanned=('photos',), indexes=('ix_photo_state_added',), count=1)


async def test_the_counts_statement_is_one_pass_over_the_visible_photos(library) -> None:
    conn, project = library
    where, params = view(project)
    statement = text(library_map_reads.counts_sql(where))
    st = await captured(lambda s: s.execute(statement, params), project)
    check(conn, st, project, never_scanned=('photos',), indexes=('ix_photo_state_added',), count=1)
