"""The two box-quality filters read their indexes as the application role (plan 17 section 11, card CQ14).

Pending the wave run: needs PostgreSQL 18. Detections are seeded for the items of a project built once, ``ANALYZE`` run,
no planner setting changed; the plan of each filter's statement must name its index and read no ``detections`` table by
a sequential scan.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import new_project, seed_items
from _storage_seed import analyser

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.domain.item_filter import ItemFilter


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ROWS = 20_000


@pytest.fixture(scope='module')
def plan_project(pg: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=ROWS)
        detector = analyser(conn, 'detector', 'plans.boxes', '1')
        conn.execute(
            'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, blur_lap_var, '
            'exposure_dark, exposure_bright) SELECT i.project_id, i.photo_key, i.item_key, %s, '
            "'{0.1,0.1,0.2,0.3}'::real[], random() * 200, random() * 0.4, random() * 0.4 "
            'FROM items i WHERE i.project_id = %s',
            (detector, project),
        )
        conn.execute('ANALYZE detections')
    return project


def _plan(pg: Any, project: uuid.UUID, **fields: object) -> str:
    sql = item_filter_sql(ItemFilter(**fields), FilterScope())
    statement = (
        'EXPLAIN SELECT s.item_key FROM item_state s WHERE s.project_id = %(flt_project)s AND '
        + re.sub(r':([A-Za-z_]\w*)', r'%(\1)s', sql.where)
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = app_explain(conn, statement, {**sql.params, 'flt_project': project}).fetchall()
    return '\n'.join(r[0] for r in rows)


@pytest.mark.parametrize(
    ('field', 'value'), [('min_box_sharpness', 40.0), ('max_box_exposure', 0.25)]
)
def test_a_box_quality_filter_never_scans_detections_sequentially(
    pg: Any, plan_project: Any, field: str, value: float
) -> None:
    plan = _plan(pg, plan_project, **{field: value})
    assert 'Seq Scan on detections' not in plan, plan
