"""The plan of the ``utility`` rule field, on a library that holds the utility meanings and their members."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator, Mapping
from typing import Any

import psycopg
import pytest
from _library_people_seed import SEED_TIMEOUT_S
from _library_query_seed import LIBRARY_QUERY_SEED
from _library_seed import unchecked_loading
from _plan_seed import analyse
from _site_plan import explain_sql
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle
from test_library9_plans import rule_statement


pytestmark = [pytest.mark.db, pytest.mark.timeout(SEED_TIMEOUT_S)]

UTILITY_MEANINGS = 10
UTILITY_MEMBER_EVERY = 200
"""One photo in 200 is a member of each of the ten utility meanings (a screenshot, a document, a receipt...): five
photos in a hundred are utility photos, as in a library people shoot rather than scan."""


def _extras(conn: Any, handle: Mapping[str, Any]) -> dict[str, Any]:
    """Ten active utility meanings, each holding one photo in :data:`UTILITY_MEMBER_EVERY`."""
    project = uuid.UUID(handle['project'])
    det = analyser(conn, 'meanings', 'meaning_set', '1')
    with unchecked_loading(conn):
        conn.execute(
            'INSERT INTO entities (project_id, kind, analyser_id) '
            "SELECT %s, 'meaning', %s FROM generate_series(1, %s)",
            (project, det, UTILITY_MEANINGS),
        )
        conn.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
            'member_count, revision, updated_at) SELECT entity_key, project_id, kind, '
            "'m' || entity_key, 'm' || entity_key, 'active', 0, 1, now() FROM entities "
            "WHERE project_id = %s AND kind = 'meaning'",
            (project,),
        )
        conn.execute(
            'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
            "document_revision) SELECT entity_key, project_id, 'utility', 'photo', true, 1 "
            "FROM entities WHERE project_id = %s AND kind = 'meaning'",
            (project,),
        )
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
            "source, weight) SELECT m.entity_key, p.project_id, 'photo', p.photo_key, 'machine', 0.9 "
            'FROM (SELECT entity_key, row_number() OVER (ORDER BY entity_key) AS i FROM entities '
            "WHERE project_id = %s AND kind = 'meaning') m "
            'JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% %s = 0',
            (project, project, UTILITY_MEMBER_EVERY),
        )
    analyse(conn, 'entity_state', 'meaning_details', 'membership_state')
    return dict(handle)


PG_SEED = Seed(_extras, on=LIBRARY_QUERY_SEED)


@pytest.fixture(scope='module')
def utility_library(pg: Any) -> Iterator[tuple[Any, uuid.UUID]]:
    """``(connection, project)``: a library of 100,000 photos holding ten active utility meanings."""
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, project


@pytest.mark.parametrize('value', [True, False])
def test_utility_reads_the_memberships_of_the_utility_meanings_by_index(
    utility_library, value: bool
) -> None:
    """The utility test is one sub-plan of the rule (an ``OR`` with the metadata flag keeps it from becoming a
    join). The planner hashes it: the memberships of the few utility meanings are read once through an index
    of ``membership_state`` instead of being probed photo by photo. Either way the work is bounded by the
    utility members and the page walks the timeline index; nothing is read in sequence."""
    conn, project = utility_library
    plan = explain_sql(conn, *rule_statement(project, 'utility', value))
    assert 'ix_photo_state_taken' in plan, plan
    assert re.search(
        r'Index (Only )?Scan using (ix_membership_state_\w+|pk_membership_state)', plan
    ), plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on membership_state' not in plan, plan
