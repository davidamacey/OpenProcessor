"""Plans of the photo-refresh statements committed with their callers (pending the wave run: needs PostgreSQL 18).

Each statement is captured from the code that sends it and explained as the application role under row-level security
(``_app_plan``), on a project of 100,000 photos beside a neighbour project, and must name its index, have no JIT
section and read no table of a library by a sequential scan:

* ``stored_at_keys`` (the member links and the path identity): ``ix_photos_storage_key``;
* ``set_source_versions``, both forms (the backfill's only-if-unknown write and the touch's write): the photo's
  primary key, ``pk_photos`` or ``ix_photos_project_photo``, one probe per photo of the batch;
* ``folder_files_page`` (the backfill's page of the ingest queue): ``pk_ingest_source_files`` in key order.

The statements that lanes B and H add (``clear_refreshed``, ``machine_faces``, the conditional health writes, the
repair group page) append their plans to this file with their functions.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, library, neighbour
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos.library_files import stored_at_keys_statement
from src.db.repos.photo_refresh import FOLDER_FILES_SQL
from src.db.repos.photos import SET_SOURCE_VERSIONS_SQL, SET_UNSET_SOURCE_VERSIONS_SQL


pytestmark = pytest.mark.db

LARGE = ('photos', 'ingest_source_files')
"""The tables that hold a row per photo or per queued file."""
FILES = 20_000


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'refresh-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        neighbour(conn, photos=200_000)
        source = conn.execute(
            "INSERT INTO ingest_sources (project_id, name, kind, config, schedule) VALUES (%s, 'lib', "
            "'folder', '{\"path\": \"/lib\"}'::jsonb, '{}'::jsonb) RETURNING id",
            (project,),
        ).fetchone()
        assert source is not None
        conn.execute(
            'INSERT INTO ingest_source_files (source_id, file_key, status, image_id) '
            "SELECT %(source)s, '/lib/' || photo_key || E'.jpg\\x1f1:2', 'done', "
            "encode(uuid_send(image_id), 'hex') FROM photos WHERE project_id = %(project)s "
            'ORDER BY photo_key LIMIT %(n)s',
            {'source': source[0], 'project': project, 'n': FILES},
        )
        analyse(conn, 'photos', 'ingest_source_files', 'ingest_sources')
        yield conn, project, source[0]


def _plan(
    conn: Any, project: uuid.UUID, statement: Any, params: dict[str, Any] | None = None
) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = app_explain(
        conn, 'EXPLAIN ' + str(compiled), {**compiled.params, **(params or {})}, project=project
    )
    return '\n'.join(r[0] for r in plan.fetchall())


def _assert_indexed(plan: str, *indexes: str) -> None:
    assert any(i in plan for i in indexes), plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_photos_of_a_batch_of_storage_keys_are_one_range_read_of_the_storage_key_index(
    planner,
) -> None:
    conn, project, _source = planner
    keys = [f'k/{n}' for n in (5, 500, 50_000)]

    plan = _plan(conn, project, stored_at_keys_statement(project, keys))

    _assert_indexed(plan, 'ix_photos_storage_key')


@pytest.mark.parametrize('statement', [SET_SOURCE_VERSIONS_SQL, SET_UNSET_SOURCE_VERSIONS_SQL])
def test_a_batch_of_versions_is_written_by_the_photo_primary_key(planner, statement) -> None:
    conn, project, _source = planner
    params = {'project': project, 'keys': [5, 500, 50_000], 'versions': ['1:2', '3:4', '5:6']}

    plan = _plan(conn, project, statement, params)

    _assert_indexed(plan, 'pk_photos', 'ix_photos_project_photo')


def test_the_folder_files_page_walks_the_queue_by_its_primary_key(planner) -> None:
    conn, project, source = planner
    params = {
        'project': project,
        'after_source': source,
        'after_file': f'/lib/{FILES // 2}.jpg\x1f1:2',
        'n': 500,
    }

    plan = _plan(conn, project, FOLDER_FILES_SQL, params)

    _assert_indexed(plan, 'pk_ingest_source_files')
