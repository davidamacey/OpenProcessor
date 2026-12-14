"""The embedding states of the items of a page.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills; no plan reads a large table in
full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import item_vector_states


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_states_of_a_page_read_the_spaces_of_the_project_then_the_vectors_by_key(
    library,
) -> None:
    conn, project = library
    keys = some(conn, project, 'item_key', 'items', 50)
    st = await captured(
        lambda s: item_vector_states.read_embedding_states(s, project, keys), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=('embedding_spaces',),
        indexes=('uq_embedding_spaces_vector_field', 'v1_i_plan_space_pkey'),
    )
