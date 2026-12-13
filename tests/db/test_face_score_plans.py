"""Plans of the two statements behind the ``expressions`` reprocess (pending the wave run: needs PostgreSQL 18).

A library of 100,000 photos beside another project's, one face each. Run as the application role (``_app_plan``), no
planner option set: the read of a chunk's faces uses ``ix_faces_photo_key`` and the update of their scores the primary
key ``pk_faces``, and neither reads ``faces`` by a sequential scan or compiles with JIT.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, library, neighbour
from sqlalchemy.dialects import postgresql

from src.db.repos import face_scores


pytestmark = pytest.mark.db

CHUNK = 64


class Planned:
    def __init__(self, conn: Any, project: uuid.UUID) -> None:
        self.conn, self.project = conn, project
        self.photos: list[int] = []
        self.faces: list[int] = []


@pytest.fixture(scope='module')
def planned(pg):
    from _research_seed import make_project
    from _storage_seed import analyser

    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'fs-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        det = analyser(conn, 'face_detector')
        conn.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score) '
            "SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
            'array_fill(0.5::real, ARRAY[10]), 0.9 FROM photos WHERE project_id = %s',
            (det, project),
        )
        neighbour(conn)
        analyse(conn, 'photos', 'faces')
        planned = Planned(conn, project)
        planned.photos = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, CHUNK),
            )
        ]
        planned.faces = [
            r[0]
            for r in conn.execute(
                'SELECT face_key FROM faces WHERE project_id = %s ORDER BY face_key LIMIT %s',
                (project, CHUNK),
            )
        ]
        yield planned


def explain(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    values = {**compiled.params, **params}
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), values).fetchall())


def test_the_faces_of_a_chunk_are_read_by_the_photo_index(planned: Planned) -> None:
    plan = explain(
        planned.conn,
        face_scores.STORED_FACES,
        {'project': planned.project, 'keys': planned.photos},
    )
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan
    assert 'JIT' not in plan, plan


def test_the_scores_are_set_by_the_face_key(planned: Planned) -> None:
    n = len(planned.faces)
    plan = explain(
        planned.conn,
        face_scores.SET_SCORES,
        {
            'project': planned.project,
            'keys': planned.faces,
            'eyes': [0.5] * n,
            'smiles': [0.5] * n,
        },
    )
    assert 'faces_pkey' in plan or 'pk_faces' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan
    assert 'JIT' not in plan, plan
