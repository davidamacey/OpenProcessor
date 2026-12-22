"""The place statements of the graph: the gazetteer, the frequent places and forgetting a centre.

Each statement is explained as the application role against the library of 100,000 photos beside its neighbour
and the tables ``_library_extras_seed`` fills; the module's text constants are the statements the product sends.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import graph_entities


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
KINDS = ['city', 'town', 'home']


async def test_the_gazetteer_reads_the_place_details_of_the_project(library) -> None:
    conn, project = library
    st = await captured(
        lambda s: s.execute(graph_entities.GAZETTEER_SQL, {'p': project, 'kinds': KINDS}), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=('place_details',),
        indexes=('ix_place_details_kind',),
        count=1,
    )


async def test_the_frequent_places_read_the_place_details_and_the_within_edges(library) -> None:
    conn, project = library
    st = await captured(
        lambda s: s.execute(graph_entities.FREQUENT_SQL, {'p': project, 'kinds': KINDS}), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=('place_details', 'entity_relations'),
        indexes=(
            'ix_entity_relations_src|pk_entity_relations',
            'ix_place_details_kind',
            'pk_place_details',
        ),
        count=1,
    )


async def test_forgetting_a_centre_writes_by_the_primary_key(library) -> None:
    conn, project = library
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT entity_key FROM place_details WHERE project_id = %s LIMIT 20', (project,)
        )
    ] or [1]
    st = await captured(
        lambda s: s.execute(graph_entities.FORGET_SQL, {'p': project, 'keys': keys}), project
    )
    check(
        conn, st, project, never_scanned=('place_details',), indexes=('pk_place_details',), count=1
    )


@pytest.mark.parametrize('policy', ['drop', 'store_coarse'])
async def test_limiting_the_centres_reads_the_places_of_the_project(library, policy: str) -> None:
    conn, project = library
    st = await captured(lambda s: graph_entities.limit_centres(s, project, policy), project)
    check(
        conn,
        st,
        project,
        never_scanned=('place_details',),
        indexes=('ix_place_details_kind',),
        count=1,
    )
