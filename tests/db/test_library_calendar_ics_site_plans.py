"""The retitle of an imported calendar.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import library_calendar_ics


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']


async def test_a_calendar_is_retitled_by_the_primary_key(library) -> None:
    conn, project = library
    key = conn.execute(
        'SELECT source_key FROM calendar_sources WHERE project_id = %s ORDER BY 1 LIMIT 1',
        (project,),
    ).fetchone()[0]
    st = await captured(
        lambda s: library_calendar_ics.retitle_source(s, project, key, 'Title', 'UTC'), project
    )
    check(conn, st, project, never_scanned=('calendar_sources',), small=True, count=1)
