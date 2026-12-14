"""The core reads: items by key, class ids, class counts, stats and the text search.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills; no plan reads a large table in
full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some, view

from src.db.repos import core_reads


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_items_are_read_by_the_primary_key_with_their_class(library) -> None:
    conn, project = library
    keys = some(conn, project, 'item_key', 'item_state', 50)
    st = await captured(
        lambda s: s.execute(core_reads.ITEMS_SQL, {'project': project, 'keys': keys}), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=BIG,
        indexes=(
            'ix_project_classes_name_key',
            'pk_item_state',
        ),
        count=1,
    )


async def test_class_ids_are_read_from_the_registry_by_name(library) -> None:
    conn, project = library
    st = await captured(
        lambda s: s.execute(
            core_reads.CLASS_IDS_SQL, {'project': project, 'names': ['car', 'truck']}
        ),
        project,
    )
    check(conn, st, project, indexes=('uq_project_classes_active_name',), count=1)


async def test_the_class_counts_read_the_summary_not_the_items(library) -> None:
    conn, project = library
    st = await captured(lambda s: core_reads.item_counts_by_class(s, project), project)
    check(conn, st, project, never_scanned=('item_state', 'sum_items_now'), count=1)
    st = await captured(
        lambda s: s.execute(core_reads.STATS_CLASSES_SQL, {'project': project}), project
    )
    check(conn, st, project, never_scanned=('item_state', 'sum_items_now'), count=1)


async def test_the_stats_counts_read_summaries_and_index_only_counts(library) -> None:
    conn, project = library
    st = await captured(lambda s: core_reads.stats_counts(s, project), project)
    check(conn, st, project, never_scanned=('sum_photos_now', 'face_state'), count=1)


async def test_the_text_search_reads_the_search_copy_through_its_index(library) -> None:
    conn, project = library
    where, params = view(project)
    st = await captured(
        lambda s: core_reads.ocr_hits(
            s,
            project,
            'word1',
            exact=False,
            min_score=0.0,
            limit=50,
            view=where,
            view_params=params,
        ),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('photo_search',),
        indexes=(
            'pk_photo_search',
            'pk_photo_state',
        ),
        count=1,
    )
    st = await captured(
        lambda s: core_reads.ocr_total(
            s,
            project,
            'word1',
            exact=False,
            min_score=0.0,
            cap=1000,
            view=where,
            view_params=params,
        ),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('photo_search',),
        indexes=('pk_photo_search', 'pk_photo_state'),
        count=1,
    )
    keys = some(conn, project, 'photo_key', 'photos', 50)
    st = await captured(
        lambda s: core_reads.ocr_best_lines(s, project, 'word1', exact=False, photo_keys=keys),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('text_lines',),
        indexes=('ix_text_lines_project_id',),
        count=1,
    )
