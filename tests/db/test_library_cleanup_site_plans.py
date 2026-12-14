"""The library clean-up reads: category totals and the duplicate files.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills; no plan reads a large table in
full.
"""

from __future__ import annotations

import uuid

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, view

from src.db.repos import library_cleanup


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_category_totals_count_the_visible_photos_to_a_cap(library) -> None:
    conn, project = library
    where, params = view(project)
    st = await captured(
        lambda s: library_cleanup.category_totals(s, where, params, cap=10_000, budget_ms=5_000),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('photos',),
        indexes=('ix_photo_state_added', 'pk_photos'),
        count=1,
    )


async def test_a_page_of_duplicate_files_walks_the_file_image_index(library) -> None:
    conn, project = library
    roots = {'source': '/x'}
    after = (uuid.uuid4(), str(uuid.uuid4()), 'dir1/f1')
    st = await captured(
        lambda s: library_cleanup.duplicate_files_page(s, project, roots, after, 50), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=('ingest_source_files', 'photos'),
        indexes=(
            'ix_ingest_source_files_image',
            'uq_photos_image_id',
        ),
        count=1,
    )


async def test_the_duplicate_file_totals_count_to_a_cap(library) -> None:
    conn, project = library
    st = await captured(
        lambda s: library_cleanup.duplicate_files_totals(
            s, project, {'source': '/x'}, cap=10_000, budget_ms=5_000
        ),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('ingest_source_files', 'photos'),
        indexes=('ix_ingest_source_files_image', 'uq_photos_image_id'),
        count=1,
    )
