"""Plans of the reads of the ``groups`` stage (G17 groups, G19 to G21; pending the wave run: needs PostgreSQL 18).

Explained as the application role under row-level security (``_app_plan``), against two projects of the same shape
(300 persons, 3,000 events, 18,000 ``present_at`` rows each, the same again as ``with`` rows, and 40 groups of 6 with
30 gatherings): a plan that reads the neighbour project, or a whole relation, shows up in the rows it reads. None may
carry a JIT section (``app_explain`` refuses one).
"""

from __future__ import annotations

import json
from typing import Any

import _graph_plan as seed
import psycopg
import pytest
from _app_plan import app_explain, rows_read
from sqlalchemy.dialects import postgresql

from src.db.repos import graph_entities, graph_reads


pytestmark = pytest.mark.db

PERSONS, EVENTS, DEGREE = 300, 3_000, 60
GROUPS, SIZE, GATHERINGS = 40, 6, 30
PAGE = 100
PERSONS_READ = 50


@pytest.fixture(scope='module')
def seeded(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        mine = seed.library(conn, 'graph-groups-a', PERSONS, EVENTS, DEGREE)
        theirs = seed.library(conn, 'graph-groups-b', PERSONS, EVENTS, DEGREE)
        for library in (mine, theirs):
            seed.present_at(conn, library, DEGREE, relation='with')
            seed.group_entities(conn, library, GROUPS, SIZE, GATHERINGS)
        conn.execute('ANALYZE entity_relations')
        conn.execute('ANALYZE group_details')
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


def _scans(plan: dict[str, Any], relation: str = 'entity_relations') -> list[dict[str, Any]]:
    found = [plan] if plan.get('Relation Name') == relation else []
    for child in plan.get('Plans', []):
        found.extend(_scans(child, relation))
    return found


def test_g19_the_days_of_every_person_read_only_this_projects_presence_rows(seeded) -> None:
    conn, mine, _theirs = seeded
    plan = _plan(conn, mine.project, graph_reads.PRESENCE_DAYS_SQL, p=mine.project)
    assert rows_read(plan, 'entity_relations') <= PERSONS * DEGREE, plan


def test_g20_a_page_of_with_sources_is_read_by_index_and_bounded_by_the_page(seeded) -> None:
    conn, mine, _theirs = seeded
    plan = _plan(conn, mine.project, graph_reads.WITH_PAGE_SQL, p=mine.project, after=0, n=PAGE)
    scans = _scans(plan)
    assert scans, plan
    assert all(n['Node Type'] != 'Seq Scan' for n in scans), plan
    assert rows_read(plan, 'entity_relations') <= 3 * PAGE * DEGREE, plan


def test_g21_the_presence_of_a_set_of_persons_is_read_by_the_source_index(seeded) -> None:
    conn, mine, _theirs = seeded
    plan = _plan(
        conn,
        mine.project,
        graph_reads.PRESENCE_OF_SQL,
        p=mine.project,
        persons=mine.persons[:PERSONS_READ],
    )
    scans = _scans(plan)
    assert scans, plan
    assert all(n['Node Type'] != 'Seq Scan' for n in scans), plan
    assert rows_read(plan, 'entity_relations') <= 2 * PERSONS_READ * DEGREE, plan


def test_g17_the_stored_groups_read_their_member_rows_by_the_source_index(seeded) -> None:
    conn, mine, _theirs = seeded
    plan = _plan(conn, mine.project, graph_entities.GROUPS_SQL, p=mine.project)
    scans = _scans(plan)
    assert scans, plan
    assert all(n['Node Type'] != 'Seq Scan' for n in scans), plan
    assert rows_read(plan, 'entity_relations') <= 4 * GROUPS * SIZE, plan
