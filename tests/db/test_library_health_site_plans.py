"""The statement that marks photos as checked.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import library_health


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_marking_photos_checked_writes_by_primary_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'photo_key', 'photos', 200)
    st = await captured(
        lambda s: s.execute(library_health.H1_MARK_CHECKED_SQL, {'project': project, 'keys': keys}),
        project,
    )
    check(conn, st, project, never_scanned=('photos',), indexes=('pk_photos',), count=1)
