"""The keyword reads of the library: the visible total and the photos under each subtree.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, view

from src.db.repos import library_keywords


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_keyword_total_is_a_capped_count_of_the_visible_keywords(library) -> None:
    conn, project = library
    st = await captured(lambda s: library_keywords.keyword_total(s, project, 1000), project)
    check(
        conn,
        st,
        project,
        never_scanned=('entity_state',),
        indexes=('uq_entity_state_keyword',),
        count=1,
    )


async def test_the_subtree_counts_read_the_members_of_the_named_keywords(library) -> None:
    conn, project = library
    keys = [
        r[0]
        for r in conn.execute(
            "SELECT entity_key FROM entity_state WHERE project_id = %s AND kind = 'keyword' ORDER BY 1 LIMIT 20",
            (project,),
        )
    ]
    where, params = view(project)
    st = await captured(lambda s: library_keywords.subtree_counts(s, keys, where, params), project)
    check(
        conn,
        st,
        project,
        never_scanned=BIG,
        indexes=(
            'ix_entity_state_parent_key',
            'ix_membership_state_weight',
            'pk_photo_state',
        ),
    )
