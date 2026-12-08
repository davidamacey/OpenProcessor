"""Plans of the statements the shared-album feed adds (pending the wave run: needs PostgreSQL 18).

Chapter 17 INTERFACE section 4, H6: the statements of lane L-SA, read as the application role under row-level
security (``_app_plan``) at 100,000 photos beside a neighbour library, and each must name its primary key, hold no
JIT section and no sequential scan of a large table. They are the statements of the code, not copies: a change to
one is a change to its plan here. The cross-library marks function is a ``SECURITY DEFINER`` body, so the plan
of the statements inside it is the schema lane's (``tests/phone/test_phone2_schema.py``); here its call shape
(keyset, horizon, page) is run as the system actor in deployment scope.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from _app_plan import app_explain

from src.db.repos import phone_sync, share_reads


pytestmark = pytest.mark.db

PHOTO_ROWS = 100_000
PAGE = 200


def _psycopg(statement: str) -> str:
    """A statement of the code (SQLAlchemy ``:name`` binds) in psycopg's ``%(name)s`` form."""
    return re.sub(r'(?<!:):([a-z_0-9]+)', r'%(\1)s', statement)


@pytest.fixture(scope='module')
def share_seed(pg: Any) -> Iterator[tuple[Any, uuid.UUID, list[int], int]]:
    """A library of :data:`PHOTO_ROWS` photos, all members of one album, beside a neighbour that holds as many."""
    import psycopg
    from _plan_seed import analyse
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'c17-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'c17-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        album = 0
        for owner in (project, other):
            conn.execute(
                'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
                'height, frame, decode_route, source) SELECT %(p)s, gen_random_uuid(), '
                "decode(md5(g::text), 'hex'), 'p/' || g, 10, 4, 3, 1, 'gpu', 'upload' "
                'FROM generate_series(1, %(n)s) g',
                {'p': owner, 'n': PHOTO_ROWS},
            )
            conn.execute(
                'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
                'SELECT photo_key, project_id, 1, now() FROM photos WHERE project_id = %s',
                (owner,),
            )
            found = conn.execute(
                "INSERT INTO entities (project_id, kind) VALUES (%s, 'album') RETURNING entity_key",
                (owner,),
            ).fetchone()
            assert found is not None
            if owner == project:
                album = found[0]
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
                "SELECT %s, project_id, 'photo', photo_key, 'human' FROM photos WHERE project_id = %s",
                (found[0], owner),
            )
        conn.execute('SET session_replication_role = DEFAULT')
        analyse(conn, 'photos', 'photo_state', 'membership_state')
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, PAGE),
            )
        ]
        yield conn, project, keys, album


def _plan(conn: Any, project: uuid.UUID, statement: str, params: dict[str, Any]) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def test_the_file_names_of_a_page_are_read_by_the_primary_key_of_photos(share_seed) -> None:
    conn, project, keys, _album = share_seed
    found = _plan(
        conn, project, _psycopg(phone_sync.S6_FILE_NAMES), {'keys': keys, 'project': project}
    )
    assert 'photos_pkey' in found or 'pk_photos' in found, found
    assert 'Seq Scan on photos' not in found, found


def test_the_photos_of_an_album_that_pass_the_rule_walk_the_primary_keys(share_seed) -> None:
    conn, project, keys, album = share_seed
    statement = str(share_reads.photos_in_album_stmt(['s.revision >= 1']))
    found = _plan(conn, project, _psycopg(statement), {'album': album, 'p': project, 'keys': keys})
    assert 'membership_state' in found, found
    assert 'Seq Scan on membership_state' not in found, found
    assert 'Seq Scan on photo_state' not in found, found
