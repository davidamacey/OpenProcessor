"""Plans of lane L-C4a's read of the stored boxes of a photo list (pending the wave run: needs
PostgreSQL 18 and about 100,000 photos).

Each statement is the repository module's own constant (``memory_subject_reads``), planned with a list of 300 photo keys against a library seeded
by ``_library_photos_seed`` beside a neighbour's rows, the planner at its defaults. Each reads by
``= ANY(keys)``, names its index and never scans ``photos``, ``faces`` or ``item_state`` sequentially;
each statement is also run, so the seeded face and box come back.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import _library_photos_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import memory_subject_reads as reads
from src.services.library import memory_subjects as ms


pytestmark = pytest.mark.db

LIST = 300
CASES: tuple[tuple[str, str, str], ...] = (
    ('SIZES_SQL', 'pk_photos', 'photos'),
    ('FACES_SQL', 'ix_faces_photo_key', 'faces'),
    ('BOXES_SQL', 'ix_item_state_photo_rank', 'item_state'),
    ('CAPTURE_SQL', 'pk_photo_capture', 'photo_capture'),
)


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = seed.seed_library_photos(conn)
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s AND photo_key %% 4 = 0 '
            'ORDER BY photo_key DESC LIMIT %s',
            (project, LIST),
        )
    ]
    return {'project': str(project), 'keys': keys}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield (
            conn,
            {
                'project': uuid.UUID(handle['project']),
                'keys': handle['keys'],
                'per_photo': reads.BOXES_PER_PHOTO,
            },
        )


@pytest.mark.parametrize(('name', 'index', 'table'), CASES, ids=[c[0] for c in CASES])
def test_each_read_uses_its_index_and_never_scans_its_table(
    planner, name: str, index: str, table: str
) -> None:
    conn, params = planner
    plan = '\n'.join(
        r[0]
        for r in app_explain(conn, 'EXPLAIN ' + _psycopg(getattr(reads, name)), params).fetchall()
    )
    assert index in plan, f'{index} is not used:\n{plan}'
    assert f'Seq Scan on {table}' not in plan, plan
    assert f'Parallel Seq Scan on {table}' not in plan, plan


def test_the_statements_return_the_seeded_face_and_box_of_every_listed_photo(planner) -> None:
    conn, params = planner
    sizes = conn.execute(_psycopg(reads.SIZES_SQL), params).fetchall()
    faces = conn.execute(_psycopg(reads.FACES_SQL), params).fetchall()
    boxes = conn.execute(_psycopg(reads.BOXES_SQL), params).fetchall()
    captures = conn.execute(_psycopg(reads.CAPTURE_SQL), params).fetchall()
    assert {c[0] for c in captures} <= set(params['keys'])
    subjects = ms.subjects_from_rows(sizes, faces, boxes, captures)
    assert set(subjects) == set(params['keys'])
    one = subjects[params['keys'][0]]
    assert (one.width, one.height) == (640, 480)
    assert [round(v, 2) for v in one.faces[0]] == [0.1, 0.1, 0.3, 0.3]
    assert len(one.objects) == 1


def test_every_statement_of_the_module_has_a_case() -> None:
    constants = {n for n in dir(reads) if n.endswith('_SQL')}
    assert constants == {c[0] for c in CASES}
    assert not {n for n in dir(ms) if n.endswith('_SQL')}, 'SQL lives in the repository'
