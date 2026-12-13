"""Plans of the reads that shape a core ``/ingest`` answer (pending the wave run: needs PostgreSQL
18 and the 100,000-photo library of ``_library_query_seed``).

Each statement is the repository's own text. Each case names the index its plan must use, and no
plan holds a sequential scan of a large table.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import core_ingest_reads as reads


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
LARGE = ('photos', 'item_state', 'faces', 'text_lines')
KEYS = list(range(1, 65))

#: (case, statement, parameters, an index name the plan must use)
CASES = [
    (
        'photos_by_image_id',
        reads.PHOTOS_BY_ID,
        {'ids': [uuid.UUID(int=1)]},
        'uq_photos_image_id',
    ),
    ('photos_by_key', reads.PHOTOS_BY_KEY, {'keys': KEYS}, 'pk_photos'),
    ('item_classes', reads.ITEM_CLASSES, {'keys': KEYS}, 'item_state'),
    ('face_counts', reads.FACE_COUNTS, {'keys': KEYS}, 'faces'),
    ('whole_photo_text', reads.WHOLE_PHOTO_TEXT, {'keys': KEYS, 'chars': 200}, 'text_lines'),
]


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    return {'project': str(seed.seed_library_query(conn))}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos', 'items', 'item_state', 'photo_state', 'entities', 'entity_state', 'membership_state',
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row is not None, f'no project {SEED_PROJECT}'
            project = row[0]
        else:
            project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
        yield conn, project


@pytest.mark.parametrize(('case', 'statement', 'params', 'index'), CASES, ids=[c[0] for c in CASES])
def test_each_read_uses_an_index_and_scans_no_large_table(
    planner, case: str, statement: Any, params: dict[str, Any], index: str
) -> None:
    conn, project = planner
    sql = _psycopg(str(statement))
    plan = '\n'.join(
        r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, {'project': project, **params}).fetchall()
    )
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    for table in LARGE:
        assert f'Seq Scan on {table} ' not in plan, f'{case}: scans {table}:\n{plan}'
