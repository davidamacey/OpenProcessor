"""The region cohort of the single-class export.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import export_reads


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_region_cohort_is_read_through_the_item_state_indexes(library) -> None:
    conn, project = library
    statement = export_reads.region_cohort(
        project, statuses=['pending', 'accepted'], class_ids=[1, 2], excluded_detector_ids=[]
    )
    st = await captured(lambda s: s.execute(statement.limit(1000)), project)
    check(
        conn,
        st,
        project,
        never_scanned=('item_state',),
        indexes=('ix_item_state_class_updated',),
        count=1,
    )
