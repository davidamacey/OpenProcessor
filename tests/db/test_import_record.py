"""Plans of the reads import and combine make on the record (pending the wave run: needs PostgreSQL 18).

Each read names the index it uses and holds no sequential scan of ``photos``, ``photo_provenance`` or
``claims`` in a project of 30,000 photos (``ANALYZE`` after the seed; no planner option is set):

- an import's lookup of a photo by its content key: ``uq_photos_image_id`` (``project_id, image_id``);
- the ledger resume and the undo walk over an import's provenance rows: ``ix_photo_provenance_import_id``;
- the combine copy's duplicate check over a set of photos: ``uq_photo_provenance_source``;
- the reconcile and undo read of an import's claims by its operation: ``uq_claims_op_subject``.

The behaviour tests (an import never overrides a person; undo leaves items a person claimed) are owed
by the steps of the lane that write the import as claims: see the lane's checkpoint.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _research_seed import make_project
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src.db.models.photos import Photo
from src.db.repos.claims import _LIVE_OF_OPERATION
from src.db.repos.photo_provenance import (
    import_provenance_statement,
    provenance_of_photos_statement,
)
from src.db.repos.upserts import any_of


pytestmark = pytest.mark.db

PHOTOS = 30_000
OPERATIONS = 30
IMPORTED = 10_000
COMBINED = 10_000


@pytest.fixture(scope='module')
def world(pg):
    """A project of 30,000 photos; the first 10,000 imported (one import), the next 10,000 combined,
    one claim per photo spread over 30 operations."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'imp-{uuid.uuid4().hex[:8]}')
        row = conn.execute(
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src', 'yolo', '[]', '{}') RETURNING id",
            (project,),
        ).fetchone()
        assert row is not None
        import_id = row[0]
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source) '
            "SELECT %s, gen_random_uuid(), decode(md5(n::text), 'hex'), 'source/' || n || '.jpg', "
            "10, 640, 480, 1, 'gpu', 'test' FROM generate_series(1, %s) AS n",
            (project, PHOTOS),
        )
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id, label_state) '
            "SELECT photo_key, project_id, 'import', %s, 'labeled' FROM photos "
            'WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (import_id, project, IMPORTED),
        )
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, '
            "origin_image_id) SELECT photo_key, project_id, 'combine', 'other', gen_random_uuid() "
            'FROM photos WHERE project_id = %s ORDER BY photo_key OFFSET %s LIMIT %s',
            (project, IMPORTED, COMBINED),
        )
        ops = [uuid.uuid4() for _ in range(OPERATIONS)]
        for op in ops:
            conn.execute(
                'INSERT INTO label_operations (id, project_id, kind, status, params, created_by, '
                "dataset_import_id) VALUES (%s, %s, 'import', 'written', '{}', 'test', %s)",
                (op, project, import_id),
            )
        conn.execute(
            'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, '
            'photo_key, subject_crop_id, subject_bbox, subject_frame, payload) '
            "SELECT project_id, 'import', 'import:' || %s::text, (%s::uuid[])[1 + photo_key % %s], "
            "'class_set', 'item', photo_key, gen_random_uuid(), '{0.1,0.1,0.5,0.5}'::real[], 1, "
            '\'{"class_name": "car", "label_source": "import", "via": "import", '
            '"labeler": "import"}\'::jsonb FROM photos WHERE project_id = %s',
            (import_id, ops, OPERATIONS, project),
        )
        conn.execute('ANALYZE')
        yield conn, project, import_id, ops


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    plan = conn.execute('EXPLAIN ' + str(compiled), compiled.params)
    return '\n'.join(r[0] for r in plan.fetchall())


def _assert_indexed(plan: str, index: str) -> None:
    assert index in plan, plan
    assert 'Seq Scan' not in plan, plan


def test_an_imports_lookup_of_a_photo_by_content_key_reads_the_unique_index(world) -> None:
    conn, project, _import_id, _ops = world
    wanted = [uuid.uuid4() for _ in range(500)]
    statement = select(Photo.image_id, Photo.photo_key).where(
        Photo.project_id == project, any_of(Photo.image_id, wanted)
    )
    _assert_indexed(_explain(conn, statement), 'uq_photos_image_id')


def test_the_ledger_resume_reads_an_imports_provenance_by_its_partial_index(world) -> None:
    conn, project, import_id, _ops = world
    plan = _explain(conn, import_provenance_statement(project, import_id, 0))
    _assert_indexed(plan, 'ix_photo_provenance_import_id')


def test_the_combine_duplicate_check_reads_the_provenance_of_a_set_by_photo_key(world) -> None:
    conn, project, _import_id, _ops = world
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s LIMIT 500', (project,)
        )
    ]
    plan = _explain(conn, provenance_of_photos_statement(project, keys, 'combine'))
    _assert_indexed(plan, 'uq_photo_provenance_source')


def test_the_reconcile_read_of_an_imports_claims_uses_the_operation_index(world) -> None:
    conn, _project, _import_id, ops = world
    plan = conn.execute(
        'EXPLAIN '
        + str(_LIVE_OF_OPERATION.text)
        .replace(':op', '%(op)s')
        .replace(':after', '%(after)s')
        .replace(':n', '%(n)s'),
        {'op': ops[0], 'after': 0, 'n': 1000},
    ).fetchall()
    text = '\n'.join(r[0] for r in plan)
    _assert_indexed(text, 'uq_claims_op_subject')
