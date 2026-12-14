"""The album member counts under the exclusion rules.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills; no plan reads a large table in
full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, view

from src.db.repos import library_albums


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_visible_member_counts_read_the_members_of_the_named_albums(library) -> None:
    conn, project = library
    albums = [
        r[0]
        for r in conn.execute(
            "SELECT entity_key FROM entity_state WHERE project_id = %s AND kind = 'album' ORDER BY 1 LIMIT 20",
            (project,),
        )
    ]
    where, params = view(project)
    st = await captured(
        lambda s: library_albums.visible_member_counts(s, albums, where, params), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=BIG,
        indexes=(
            'ix_membership_state_weight',
            'pk_photo_state',
        ),
        count=1,
    )
