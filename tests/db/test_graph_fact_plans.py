"""Plans of the reads behind the facts served of the graph (G13 often-with, G14 groups of a person, the members of
groups, the labels of entities; pending the wave run: needs PostgreSQL 18).

Explained as the application role under row-level security (``_app_plan``), against two projects of the same shape
(300 persons, 3,000 events, the persons' ``with`` rows, 40 groups of 6 with 30 gatherings): a plan that reads the
neighbour project, or a whole relation, shows up in the rows it reads. None may carry a JIT section (``app_explain``
refuses one).
"""

from __future__ import annotations

import json
from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _app_plan import app_explain, rows_read
from sqlalchemy.dialects import postgresql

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


def _plan(conn: Any, project: Any, statement: Any, **params: Any) -> dict[str, Any]:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    raw = app_explain(
        conn,
        'EXPLAIN (ANALYZE, FORMAT JSON) ' + str(compiled),
        {**compiled.params, **params},
        project=project,
    ).fetchone()[0]
    return (raw if isinstance(raw, list) else json.loads(raw))[0]['Plan']


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _scans(plan: dict[str, Any], relation: str = 'entity_relations') -> list[dict[str, Any]]:
    return [n for n in _nodes(plan) if n.get('Relation Name') == relation]


def test_g13_often_with_reads_one_persons_with_rows_by_index(seeded) -> None:
    conn, mine, _theirs = seeded
    plan = _plan(
        conn,
        mine.project,
        reads.OFTEN_WITH_SQL,
        p=mine.project,
        person=mine.persons[5],
        excluded=[mine.persons[250]],
        n=6,
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= 2 * DEGREE, plan
    assert 'JIT' not in json.dumps(plan)


def test_g14_the_groups_of_a_person_probe_each_groups_members_once(seeded) -> None:
    conn, mine, _theirs = seeded
    plan = _plan(
        conn,
        mine.project,
        reads.GROUPS_OF_PERSON_SQL,
        p=mine.project,
        person=mine.persons[3],
        excluded=[mine.persons[250]],
        n=10,
    )
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= 4 * GROUPS * SIZE, plan
    assert 'JIT' not in json.dumps(plan)


def test_the_members_of_a_few_groups_are_the_primary_key_prefix(seeded) -> None:
    conn, mine, _theirs = seeded
    groups = [
        k
        for (k,) in conn.execute(
            "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'social_group' LIMIT 10",
            (mine.project,),
        ).fetchall()
    ]
    plan = _plan(conn, mine.project, reads.GROUP_MEMBERS_SQL, p=mine.project, groups=groups)
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan)), plan
    assert rows_read(plan, 'entity_relations') <= 4 * len(groups) * SIZE, plan
    assert 'JIT' not in json.dumps(plan)


def test_the_labels_of_a_set_of_entities_are_primary_key_probes(seeded) -> None:
    conn, mine, _theirs = seeded
    keys = mine.persons[:12]
    plan = _plan(conn, mine.project, reads.ENTITY_LABELS_SQL, p=mine.project, keys=keys)
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan, 'entities')), plan
    assert all(n['Node Type'] != 'Seq Scan' for n in _scans(plan, 'place_details')), plan
    assert rows_read(plan, 'entities') <= 2 * len(keys), plan
