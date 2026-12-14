"""Inserting the entities a machine made.

Each statement is captured from the function that sends it (``_site_plans.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plans import LIBRARY_SEED, captured, check, library

from src.db.repos import gallery_state


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_machine_entities_are_two_multi_row_inserts(library) -> None:
    conn, project = library
    analyser = conn.execute('SELECT analyser_id FROM analysers LIMIT 1').fetchone()[0]
    rows = [(f'plan keyword {n}', {'analyser_id': analyser}) for n in range(30)]
    st = await captured(
        lambda s: gallery_state.create_machine_entities(s, project, 'keyword', rows), project
    )
    check(conn, st, project, never_scanned=('entities', 'entity_state'))
