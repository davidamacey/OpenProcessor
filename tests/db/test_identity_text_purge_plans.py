"""Plans of the statements that take text on an object out of the stored rows (pending the wave run:
needs PostgreSQL 18 and a library of 100,000 photos, one item and one box each, one whole-photo line
per photo, and a neighbour project beside it).

Every statement is a module constant of ``src/db/repos/identity_text_purge.py``, explained as the owner
role with the planner at its defaults. The plan must name the index of the statement and hold no
sequential scan of a large table.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse, boxes, library, neighbour
from _research_seed import make_project
from _storage_seed import analyser

from src.db.repos import identity_text_purge as repo


pytestmark = pytest.mark.db

BIG = ('photos', 'items', 'region_boxes', 'box_state', 'box_texts', 'text_lines', 'claims')
SAMPLE = 1000


@pytest.fixture(scope='module')
def world(pg: Any):
    """``(connection, project, a sample of items)``."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'itpurge-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        det = analyser(conn, 'region_stage', 'region', '1')
        boxes(conn, project, det)
        reader = analyser(conn, 'text_reader', 'reader', '1')
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            "SELECT project_id, photo_key, %s, 0, 'LINE' || photo_key, '{0.1,0.1,0.2,0.2}'::real[] "
            'FROM photos WHERE project_id = %s ORDER BY photo_key',
            (reader, project),
        )
        other = neighbour(conn)
        boxes(conn, other, det)
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            "SELECT project_id, photo_key, %s, 0, 'OTHER' || photo_key, '{0.1,0.1,0.2,0.2}'::real[] "
            'FROM photos WHERE project_id = %s ORDER BY photo_key',
            (reader, other),
        )
        analyse(conn, 'photos', 'items', 'region_boxes', 'box_state', 'text_lines')
        items = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key LIMIT %s',
                (project, SAMPLE),
            )
        ]
        yield conn, project, items


def _plan(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    sql = statement.text
    for name in params:
        sql = sql.replace(f':{name}', f'%({name})s')
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + sql, params).fetchall())


def _no_seq_scan_of_big_tables(plan: str) -> None:
    for table in BIG:
        assert not re.search(rf'Seq Scan on {table}\b', plan), plan


def test_the_scrub_reads_the_photo_index_of_the_lines_and_the_box_key(world: Any) -> None:
    conn, project, items = world
    plan = _plan(
        conn,
        repo.DROP_OVERLAPPING_LINES,
        {'items': items, 'project': project, 'share': repo.LINE_OVERLAP},
    )
    assert 'ix_text_lines_photo_key' in plan, plan
    assert 'uq_box_state_item_box' in plan, plan
    _no_seq_scan_of_big_tables(plan)
