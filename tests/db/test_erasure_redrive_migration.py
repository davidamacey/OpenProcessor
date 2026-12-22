"""``0108_erasure_redrive`` on a real database: the two columns and the index come and go, and a row with
work left takes its reach and its person from its job (database tier, needs PostgreSQL 18)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _config_fixtures import make_project
from alembic import command
from sqlalchemy import inspect

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0107_model_purpose'
ADDED = {'reach_copies', 'actor_user_key'}
INDEX = 'ix_erasure_jobs_work_left'


def _move(pg: PgDatabase, revision: str, *, down: bool) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        (command.downgrade if down else command.upgrade)(cfg, revision)
        conn.commit()
    engine.dispose()


def _added(pg: PgDatabase) -> tuple[set[str], bool]:
    with pg.engine('owner').connect() as conn:
        found = inspect(conn)
        columns = {c['name'] for c in found.get_columns('erasure_jobs')} & ADDED
        return columns, INDEX in {i['name'] for i in found.get_indexes('erasure_jobs')}


def _job(conn: psycopg.Connection, project: uuid.UUID, kind: str, subject: str) -> uuid.UUID:
    job = uuid.uuid4()
    conn.execute(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by, params) '
        "VALUES (%s, %s, %s, 'library', 'queued', interval '1 hour', 'test', "
        "jsonb_build_object('subject', %s::text))",
        (job, project, kind, subject),
    )
    conn.execute("UPDATE jobs SET status = 'failed', finished_at = now() WHERE id = %s", (job,))
    return job


def test_only_a_librarys_trash_and_photo_erasures_take_a_reach_over_copies(pg: PgDatabase) -> None:
    assert _added(pg) == (ADDED, True)
    _move(pg, PREVIOUS, down=True)
    assert _added(pg) == (set(), False)

    library = make_project(pg, f'lib-{uuid.uuid4().hex[:6]}')
    workspace = make_project(pg, f'van-{uuid.uuid4().hex[:6]}')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (library,))
        cases = [
            (library, 'library_trash_expire', 'trash', 'photo', True),
            (library, 'library_erasure', 'photo', 'photo', True),
            (library, 'noop', 'photo', 'photo', False),
            (library, 'library_erasure', 'person', 'person', False),
            (workspace, 'library_erasure', 'trash', 'photo', False),
        ]
        wanted: dict[int, bool | None] = {}
        for project, kind, subject, subject_kind, reaches in cases:
            job = _job(conn, project, kind, subject)
            added = conn.execute(
                'INSERT INTO erasure_jobs (project_id, subject_kind, state, job_id, pending_files) '
                "VALUES (%s, %s, 'running', %s, ARRAY['derived:a']) RETURNING id",
                (project, subject_kind, job),
            ).fetchone()
            assert added is not None
            wanted[added[0]] = reaches
        gone = conn.execute(
            'INSERT INTO erasure_jobs (project_id, subject_kind, state, pending_files) '
            "VALUES (%s, 'photo', 'failed', ARRAY['derived:a']) RETURNING id",
            (library,),
        ).fetchone()
        assert gone is not None
        wanted[gone[0]] = None  # no job is left to say how far it reached

    _move(pg, 'head', down=False)
    assert _added(pg) == (ADDED, True)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found: dict[int, bool | None] = dict(
            conn.execute('SELECT id, reach_copies FROM erasure_jobs').fetchall()
        )
    assert found == wanted
