"""The count of the photos without colours.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import library_colours


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_photos_without_colours_are_counted_to_a_cap_through_an_index(library) -> None:
    conn, project = library
    st = await captured(lambda s: library_colours.photos_without_colours(s, project, 1000), project)
    check(
        conn,
        st,
        project,
        never_scanned=('photos', 'photo_state'),
        indexes=(
            'ix_photo_signals_no_colours',
            'pk_photo_state',
        ),
        count=1,
    )
