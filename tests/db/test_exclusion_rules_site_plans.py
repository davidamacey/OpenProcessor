"""The photos a live decision names the rule on.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check_bodies, library

from src.db.repos import exclusion_rules


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_live_decision_photos_are_read_by_the_rule(library) -> None:
    conn, project = library
    st = await captured(lambda s: exclusion_rules.live_decision_photos(s, 'rule-1'), project)
    check_bodies(
        conn, st, project, never_scanned=('claims',), contains=('ix_claims_exclusion_rule',)
    )
