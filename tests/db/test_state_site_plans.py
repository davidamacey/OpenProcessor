"""The state writer's read of stored ranks, planned as the application role on the library of 100,000 photos.

The statement is captured from the function that sends it (``_site_plan.captured``) and explained under row-level
security; it reads the rows of its item keys through the primary key of ``item_state`` (``pk_item_state``).
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import state


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('item_state', 'items', 'photos')


async def test_load_ranks_reads_the_state_of_its_keys_through_the_primary_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'item_key', 'item_state', 200)
    assert len(keys) == 200
    st = await captured(lambda s: state.load_ranks(s, keys), project)
    check(conn, st, project, never_scanned=BIG, indexes=('pk_item_state',), count=1)
