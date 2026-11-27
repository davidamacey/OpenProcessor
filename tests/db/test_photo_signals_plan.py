"""Plans of the writes a library ingest makes for a photo's quality signals (lane B0c).

Pending the wave run: ``.venv/bin/python -m pytest -m db tests/db/test_photo_signals_plan.py -q --no-cov``.
Both statements are the ones ``upsert_results`` sends for its ``photo_signals`` and ``faces`` rows
(``upsert_distinct``, ``ON CONFLICT ... DO UPDATE ... WHERE ... IS DISTINCT FROM``): the photo's row
arbitrates on its primary key, a face's on its unique ``(project_id, face_id)``; neither reads a table
by a sequential scan. The tables are written, so an empty database is the realistic plan (one row per
statement).
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from sqlalchemy.dialects import postgresql

from src.db.models.gallery import PhotoSignal
from src.db.models.items import Face
from src.db.repos.upserts import _statements


pytestmark = pytest.mark.db


@pytest.fixture(scope='module')
def conn(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as connection:
        yield connection


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params))


def test_the_photo_signals_upsert_arbitrates_on_the_primary_key(conn) -> None:
    rows = [
        {
            'photo_key': 1,
            'project_id': uuid.uuid4(),
            'analyser_id': 1,
            'sharpness': 25.0,
            'exposure': 0.375,
        }
    ]
    [statement] = _statements(
        PhotoSignal, rows, key=('photo_key',), no_compare=(), set_extra=None, guard=None
    )
    plan = _explain(conn, statement)
    assert 'pk_photo_signals' in plan, plan
    assert 'Seq Scan on photo_signals' not in plan, plan


def test_a_face_upsert_with_its_sharpness_arbitrates_on_the_face_id_index(conn) -> None:
    rows = [
        {
            'project_id': uuid.uuid4(),
            'face_id': uuid.uuid4(),
            'photo_key': 1,
            'analyser_id': 1,
            'bbox': [0.1, 0.1, 0.2, 0.2],
            'landmarks': [0.0] * 10,
            'det_score': 0.9,
            'quality': 0.5,
            'sharpness': 12.5,
            'yaw_deg': 0.0,
            'eyes_open': None,
            'side_px': 400,
            'person_item_key': None,
        }
    ]
    [statement] = _statements(
        Face, rows, key=('project_id', 'face_id'), no_compare=(), set_extra=None, guard=None
    )
    plan = _explain(conn, statement)
    assert 'uq_faces_face_id' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan
