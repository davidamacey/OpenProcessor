"""Plans of the statements the ingest path adds (15c S1a-ii), at the size a library holds.

Against ``OP_CH2_SEED_PROJECT`` when it names a project (the gate runs this file on the seeded database), else a
project of our own at library size (``_plan_seed``), no planner option set. They live apart from
``test_ingest_record.py``, whose module mark uses ``pg_registry``: that fixture empties the project registry before
each test, which would delete the gate's seed.

Pending the wave run: ``.venv/bin/python -m pytest -m db tests/db/test_ingest_record_plans.py -q --no-cov``.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.gallery import PhotoDerivative
from src.db.models.photos import Photo
from src.db.repos import claims
from src.db.repos.photos import NewPhoto, _values
from src.db.repos.upserts import any_of


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'ing-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    neighbour(conn)
    # the attach read joins claims to the wanted items: with no claims the planner starts from the
    # empty table (the earlier tests of the old module happened to leave rows there)
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, photo_key, '
        "subject_crop_id, subject_bbox, subject_frame, payload) SELECT project_id, 'human', "
        "'plan-seed', gen_random_uuid(), 'excluded', 'item', photo_key, crop_id, "
        '\'{0.1,0.1,0.5,0.5}\', 1, \'{"reason": "x"}\' FROM items WHERE project_id = %s',
        (project,),
    )
    conn.execute('ANALYZE')
    return {'project': str(project)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state', 'claims'))


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params)
    return '\n'.join(r[0] for r in plan.fetchall())


def _no_seq_scan(plan: str, *tables: str) -> None:
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_photo_lookup_by_image_id_uses_the_unique_index(planner) -> None:
    conn, project = planner
    ids = [uuid.uuid4(), uuid.uuid4()]
    plan = _explain(
        conn,
        select(Photo.image_id, Photo.photo_key).where(
            Photo.project_id == project, any_of(Photo.image_id, ids)
        ),
    )
    assert 'uq_photos_image_id' in plan, plan
    _no_seq_scan(plan, 'photos')


def test_insert_photos_arbitrates_on_the_image_id_index(planner) -> None:
    conn, project = planner
    row = _values(
        project,
        NewPhoto(
            image_id=uuid.uuid4().hex,
            imohash=b'\x01' * 16,
            content_sha256=b'\x02' * 32,
            storage_key='up/x.jpg',
            size_bytes=10,
            width=4,
            height=3,
            frame=1,
            decode_route='gpu',
            source='test',
        ),
    )
    plan = _explain(
        conn,
        pg_insert(Photo)
        .values([row])
        .on_conflict_do_nothing(index_elements=['project_id', 'image_id']),
    )
    assert 'uq_photos_image_id' in plan, plan


def test_the_attach_read_of_an_item_set_uses_the_primary_key(planner) -> None:
    conn, _project = planner
    plan = '\n'.join(
        r[0] for r in app_explain(conn, 'EXPLAIN ' + str(claims._FOR_ITEMS.compile(
            dialect=postgresql.psycopg.dialect()
        )).replace('%(keys)s', 'ARRAY[1,2,3]::bigint[]')).fetchall()
    )  # fmt: skip
    assert 'pk_items' in plan, plan
    _no_seq_scan(plan, 'items', 'photos')


def test_the_photo_derivatives_upsert_arbitrates_on_the_primary_key(planner) -> None:
    conn, _project = planner
    plan = _explain(
        conn,
        pg_insert(PhotoDerivative)
        .values([{'photo_key': 1, 'project_id': uuid.uuid4(), 'analyser_id': 1, 'aspect': 1.0}])
        .on_conflict_do_update(index_elements=['photo_key'], set_={'aspect': 1.0}),
    )
    assert 'pk_photo_derivatives' in plan, plan
