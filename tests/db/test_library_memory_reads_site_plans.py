"""The exclusion of memories about excluded persons.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import library_memory_reads


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


async def test_the_not_about_excluded_condition_reads_the_relations_by_their_keys(library) -> None:
    conn, project = library
    statement = (
        'SELECT d.entity_key FROM event_details d WHERE d.project_id = :project '
        + library_memory_reads.NOT_ABOUT_EXCLUDED
    )
    persons = some(conn, project, 'entity_key', 'entities', 3)
    from sqlalchemy import text

    st = await captured(
        lambda s: s.execute(
            text(statement).bindparams(), {'project': project, 'excluded_persons': persons}
        ),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('entity_relations',),
        indexes=(
            'ix_entity_relations_src',
            'ix_event_details_range',
        ),
        count=1,
    )
