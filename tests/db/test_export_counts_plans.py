"""The pending region count of an export.

Each statement is captured from the function that sends it (``_site_plans.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plans import LIBRARY_SEED, captured, check, library

from src.db.repos import export_counts


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_pending_region_count_reads_the_summary_by_project(library) -> None:
    conn, project = library
    st = await captured(
        lambda s: s.execute(
            export_counts.PENDING_REGION_SQL, {'project': project, 'statuses': ['pending']}
        ),
        project,
    )
    check(conn, st, project, never_scanned=('sum_region_now',), count=1)
