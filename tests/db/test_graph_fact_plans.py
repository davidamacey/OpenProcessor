"""Plans of the reads behind the facts served of the graph (G13 often-with, G14 groups of a person, the members of
groups, the labels of entities; pending the wave run: needs PostgreSQL 18).

Explained as the application role under row-level security (``_app_plan``), against two projects of the same shape
(300 persons, 3,000 events, the persons' ``with`` rows, 40 groups of 6 with 30 gatherings): a plan that reads the
neighbour project, or a whole relation, shows up in the rows it reads. None may carry a JIT section (``app_explain``
refuses one).
"""

from __future__ import annotations

from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _site_plan import Statement, check, compiled

from src.db.repos import graph_fact_reads as reads


pytestmark = pytest.mark.db

PERSONS, EVENTS, DEGREE = 300, 3_000, 60
GROUPS, SIZE, GATHERINGS = 40, 6, 30


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        mine = seed.library(conn, 'graph-facts-a', PERSONS, EVENTS, DEGREE)
        theirs = seed.library(conn, 'graph-facts-b', PERSONS, EVENTS, DEGREE)
        for library in (mine, theirs):
            seed.present_at(conn, library, DEGREE, relation='with')
            seed.group_entities(conn, library, GROUPS, SIZE, GATHERINGS)
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
                "SELECT k, %s, 'person', 'Person ' || k, 'active', 1, now() FROM unnest(%s::bigint[]) AS k",
                (library.project, library.persons),
            )
        conn.execute('ANALYZE entity_relations')
        conn.execute('ANALYZE group_details')
        conn.execute('ANALYZE entity_state')
        yield conn, mine, theirs


def _sent(statement: Any, **params: Any) -> list[Statement]:
    return [Statement(*compiled(statement, params))]


def test_g13_often_with_reads_one_persons_with_rows_by_index(seeded) -> None:
    conn, mine, _theirs = seeded
    sent = _sent(
        reads.OFTEN_WITH_SQL,
        p=mine.project,
        person=mine.persons[5],
        excluded=[mine.persons[250]],
        n=6,
    )
    check(
        conn,
        sent,
        mine.project,
        never_scanned=('entity_relations',),
        bounded={'entity_relations': 2 * DEGREE},
    )


def test_g14_the_groups_of_a_person_probe_each_groups_members_once(seeded) -> None:
    conn, mine, _theirs = seeded
    sent = _sent(
        reads.GROUPS_OF_PERSON_SQL,
        p=mine.project,
        person=mine.persons[3],
        excluded=[mine.persons[250]],
        n=10,
    )
    check(
        conn,
        sent,
        mine.project,
        never_scanned=('entity_relations',),
        bounded={'entity_relations': 4 * GROUPS * SIZE},
    )


def test_the_members_of_a_few_groups_are_the_primary_key_prefix(seeded) -> None:
    conn, mine, _theirs = seeded
    groups = [
        k
        for (k,) in conn.execute(
            "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'social_group' LIMIT 10",
            (mine.project,),
        ).fetchall()
    ]
    check(
        conn,
        _sent(reads.GROUP_MEMBERS_SQL, p=mine.project, groups=groups),
        mine.project,
        never_scanned=('entity_relations',),
        bounded={'entity_relations': 4 * len(groups) * SIZE},
    )


def test_the_labels_of_a_set_of_entities_are_primary_key_probes(seeded) -> None:
    conn, mine, _theirs = seeded
    keys = mine.persons[:12]
    check(
        conn,
        _sent(reads.ENTITY_LABELS_SQL, p=mine.project, keys=keys),
        mine.project,
        never_scanned=('entities', 'place_details'),
        bounded={'entities': 2 * len(keys)},
    )
