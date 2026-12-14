"""The note and the accepted calendar description of a collection.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, check_bodies, library, some
from sqlalchemy import text

from src.db.repos import entity_words


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']


async def test_the_notes_of_collections_are_read_by_the_entity_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'entity_key', 'entity_state', 50)
    st = await captured(lambda s: entity_words.notes_of(s, keys), project)
    check(conn, st, project, never_scanned=('entity_state',), indexes=('pk_entity_state',), count=1)


async def test_the_accepted_description_reads_the_matches_of_the_event_by_index(library) -> None:
    conn, project = library
    key = some(conn, project, 'entity_key', 'event_details', 1)[0]
    st = await captured(lambda s: entity_words.accepted_description(s, key), project)
    check(conn, st, project, never_scanned=('calendar_matches',), count=1)


async def test_a_title_match_probes_the_word_index_through_the_definer_function(library) -> None:
    conn, project = library
    conjunct = entity_words.title_match('e.entity_key', 'e.name')
    statement = text(  # nosec B608  a constant fragment of the module under test; values are bound
        f'SELECT e.entity_key FROM entity_state e WHERE e.project_id = :p AND {conjunct}'
    )
    st = await captured(
        lambda s: s.execute(statement, {'p': project, 'title_q': 'name:*'}), project
    )
    check_bodies(
        conn, st, project, never_scanned=('entity_state',), contains=('ix_entity_state_words',)
    )
