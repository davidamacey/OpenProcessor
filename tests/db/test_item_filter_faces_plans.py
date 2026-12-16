"""The three face filters read their indexes as the application role (card F7a, plan 17 section 3.6).

Pending the wave run: needs PostgreSQL 18. A project of items is built once, each item has a detection box and a face
inside it, ``ANALYZE`` runs, no planner setting changes;
through ``ix_faces_photo_key`` and ``detections`` through ``uq_detections_item_analyser`` (never in full), and read
no person, face state or vector table.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _item_read_support import new_project, seed_items
from _site_plan import assert_plan, connect, plan_pg
from _storage_seed import analyser

from src.db.queries.item_filter import FilterScope, faces as faces_family, item_filter_sql
from src.domain.item_filter import ItemFilter


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

ROWS = 20_000


@pytest.fixture(scope='module')
def plan_project(pg: Any) -> Any:
    with connect(pg) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=ROWS)
        detector = analyser(conn, 'detector', 'plans.faces', '1')
        face_detector = analyser(conn, 'face_detector', 'plans.faces', '1')
        conn.execute(
            'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox) '
            "SELECT i.project_id, i.photo_key, i.item_key, %s, '{0.0,0.0,1.0,1.0}'::real[] "
            'FROM items i WHERE i.project_id = %s',
            (detector, project),
        )
        conn.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, sharpness, '
            'eyes_closed, smile) SELECT i.project_id, i.photo_key, gen_random_uuid(), %s, '
            "'{0.4,0.4,0.6,0.6}'::real[], random() * 200, random(), random() "
            'FROM items i WHERE i.project_id = %s',
            (face_detector, project),
        )
        conn.execute('ANALYZE detections')
        conn.execute('ANALYZE faces')
    return project


def _statement(project: uuid.UUID, **fields: object) -> tuple[str, dict[str, Any]]:
    scope = FilterScope(project_id=project, faces_served=True)
    sql = item_filter_sql(ItemFilter(**fields), scope)
    # a page, as the lists read it: newest first, bounded
    statement = (
        'SELECT s.item_key FROM item_state s WHERE s.project_id = :flt_project AND '
        + sql.where
        + ' ORDER BY s.item_key DESC LIMIT 30'
    )
    return statement, {**sql.params, 'flt_project': project}


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('face_eyes', 'closed'),
        ('face_eyes', 'open'),
        ('face_smiling', True),
        ('min_face_sharpness', 40.0),
    ],
)
def test_a_face_filter_reads_the_faces_of_the_photo_by_its_index_and_never_in_full(
    pg: Any, plan_project: Any, field: str, value: object
) -> None:
    assert {field} <= faces_family.FIELDS
    plan = plan_pg(pg, *_statement(plan_project, **{field: value}))
    assert_plan(plan, ('ix_faces_photo_key',), never_scanned=('faces',))
