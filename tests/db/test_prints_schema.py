"""Revision 0035_prints_books on a real PostgreSQL (pending the wave run): policies, checks, keys, cascades and
the round trip.

The catalogue comparisons (tables, keys, indexes, policies, foreign keys) are in ``test_schema_matches_plan.py``
and ``test_storage_schema_matches_plan.py``; the migrate and drift checks are in ``test_migrations.py``; the
plans of the statements are in ``test_prints_plans.py``. This file proves the policy refuses another project's
rows, each check refuses a bad value, a delete cascades or sets null as planned, and up, down, up leaves the
same schema.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import _prints_plan as plan
import psycopg
import pytest
from _research_seed import make_job, make_project
from _storage_seed import photo
from alembic import command
from psycopg import errors

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

BASE_HEAD = '0034_library_backup'
"""The head this revision was written against; the coordinator re-points it with ``down_revision``."""
PROJECT_TABLES = sorted(plan.TABLES - plan.UNPROTECTED)
DOCUMENT = (
    'INSERT INTO print_documents (project_id, kind, title, source_kind, source_body, profile_id, '
    'page_size_id, options, layout, state, n_photos) '
    "VALUES (%s, %s, 'T', %s, '{}', 'office', 'a4', '{}', '{}', %s, 0) RETURNING print_key"
)
OUTPUT = (
    'INSERT INTO print_outputs (project_id, print_key, layout_revision, media, status) '
    'VALUES (%s, %s, 0, %s, %s) RETURNING output_key'
)


@pytest.fixture(scope='module')
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        yield connection


@pytest.fixture(scope='module')
def world(conn) -> dict[str, Any]:
    return {
        'a': make_project(conn, f'p12-{uuid.uuid4().hex[:8]}'),
        'b': make_project(conn, f'p12-{uuid.uuid4().hex[:8]}'),
    }


def _document(
    conn, project, *, kind: str = 'book', source: str = 'album', state: str = 'draft'
) -> int:
    return conn.execute(DOCUMENT, (project, kind, source, state)).fetchone()[0]


def _count(conn, table: str, where: str, params: tuple[Any, ...]) -> int:
    return conn.execute(f'SELECT count(*) FROM {table} WHERE {where}', params).fetchone()[0]  # nosec B608


def test_another_projects_rows_are_never_seen_and_never_written(pg: PgDatabase, conn) -> None:
    mine = make_project(conn, f'p12-rls-{uuid.uuid4().hex[:6]}')
    theirs = make_project(conn, f'p12-rls-{uuid.uuid4().hex[:6]}')
    document = _document(conn, mine)
    conn.execute(
        'INSERT INTO print_members (print_key, photo_key, project_id) VALUES (%s, %s, %s)',
        (document, photo(conn, mine, 'p12-rls'), mine),
    )
    conn.execute(OUTPUT, (mine, document, 'pdf', 'queued'))
    for table in PROJECT_TABLES:
        for bound, seen in ((theirs, 0), (mine, 1)):
            with psycopg.connect(pg.conninfo('app')) as app:
                app.execute("SELECT set_config('op.scope', 'project', true)")
                app.execute("SELECT set_config('op.project_id', %s, true)", (str(bound),))
                found = app.execute(f'SELECT count(*) FROM {table}').fetchone()  # nosec B608
                assert found == (seen,), (table, bound)
                if bound == theirs:
                    with pytest.raises(errors.InsufficientPrivilege):
                        app.execute(
                            f'INSERT INTO {table} (project_id) VALUES (%s)',  # nosec B608
                            (mine,),
                        )


@pytest.mark.parametrize(
    ('column', 'value'),
    [('kind', 'poster'), ('source_kind', 'folder'), ('state', 'ready')],
)
def test_a_document_value_outside_its_list_is_refused(conn, world, column: str, value: str) -> None:
    values = {'kind': 'book', 'source_kind': 'album', 'state': 'draft', column: value}
    with pytest.raises(errors.CheckViolation):
        conn.execute(DOCUMENT, (world['a'], values['kind'], values['source_kind'], values['state']))


@pytest.mark.parametrize(('column', 'value'), [('media', 'png'), ('status', 'stale')])
def test_an_output_value_outside_its_list_is_refused(conn, world, column: str, value: str) -> None:
    document = _document(conn, world['a'])
    values = {'media': 'pdf', 'status': 'queued', column: value}
    with pytest.raises(errors.CheckViolation):
        conn.execute(OUTPUT, (world['a'], document, values['media'], values['status']))


def test_every_listed_value_is_accepted(conn, world) -> None:
    def stored(table: str, column: str, key_column: str, key: Any) -> Any:
        query = f'SELECT {column} FROM {table} WHERE {key_column} = %s'  # nosec B608
        return conn.execute(query, (key,)).fetchone()[0]

    for kind in plan.TABLE_CHECKS['print_documents', 'ck_print_documents_kind']:
        key = _document(conn, world['a'], kind=kind)
        assert stored('print_documents', 'kind', 'print_key', key) == kind
    for source in plan.TABLE_CHECKS['print_documents', 'ck_print_documents_source_kind']:
        key = _document(conn, world['a'], source=source)
        assert stored('print_documents', 'source_kind', 'print_key', key) == source
    for state in plan.TABLE_CHECKS['print_documents', 'ck_print_documents_state']:
        key = _document(conn, world['a'], state=state)
        assert stored('print_documents', 'state', 'print_key', key) == state
    document = _document(conn, world['a'])
    for media in plan.TABLE_CHECKS['print_outputs', 'ck_print_outputs_media']:
        output = conn.execute(OUTPUT, (world['a'], document, media, 'queued')).fetchone()[0]
        assert stored('print_outputs', 'media', 'output_key', output) == media
    for status in plan.TABLE_CHECKS['print_outputs', 'ck_print_outputs_status']:
        output = conn.execute(OUTPUT, (world['a'], document, 'pdf', status)).fetchone()[0]
        assert stored('print_outputs', 'status', 'output_key', output) == status


def test_the_wire_id_is_a_uuid_by_default_and_unique_with_its_project(conn, world) -> None:
    first = _document(conn, world['a'])
    print_id = conn.execute(
        'SELECT print_id FROM print_documents WHERE print_key = %s', (first,)
    ).fetchone()[0]
    assert isinstance(print_id, uuid.UUID)
    assert print_id.version == 7
    columns = (
        'project_id, print_id, kind, title, source_kind, source_body, profile_id, page_size_id, '
        'options, layout, state, n_photos'
    )
    insert = (
        f'INSERT INTO print_documents ({columns}) '  # nosec B608
        "VALUES (%s, %s, 'book', 'T', 'album', '{}', 'office', 'a4', '{}', '{}', 'draft', 0)"
    )
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (world['a'], print_id))
    conn.execute(insert, (world['b'], print_id))


def test_a_member_is_one_row_per_document_and_photo(conn, world) -> None:
    document = _document(conn, world['a'])
    key = photo(conn, world['a'], 'p12-member-unique')
    insert = 'INSERT INTO print_members (print_key, photo_key, project_id) VALUES (%s, %s, %s)'
    conn.execute(insert, (document, key, world['a']))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (document, key, world['a']))


def test_erasing_a_photo_removes_its_member_rows_only(conn, world) -> None:
    document = _document(conn, world['a'])
    erased = photo(conn, world['a'], 'p12-erased')
    kept = photo(conn, world['a'], 'p12-kept')
    for key in (erased, kept):
        conn.execute(
            'INSERT INTO print_members (print_key, photo_key, project_id) VALUES (%s, %s, %s)',
            (document, key, world['a']),
        )
    conn.execute(OUTPUT, (world['a'], document, 'pdf', 'done'))
    conn.execute('UPDATE print_documents SET n_photos = 2 WHERE print_key = %s', (document,))
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (erased,))
    members = conn.execute(
        'SELECT photo_key FROM print_members WHERE print_key = %s', (document,)
    ).fetchall()
    assert members == [(kept,)]
    assert _count(conn, 'print_documents', 'print_key = %s', (document,)) == 1
    assert _count(conn, 'print_outputs', 'print_key = %s', (document,)) == 1
    # the document now holds fewer member rows than n_photos: it is stale
    assert conn.execute(
        'SELECT n_photos FROM print_documents WHERE print_key = %s', (document,)
    ).fetchone() == (2,)


def test_deleting_a_document_removes_its_members_and_outputs_only(conn, world) -> None:
    document = _document(conn, world['a'])
    other = _document(conn, world['a'])
    key = photo(conn, world['a'], 'p12-doc-delete')
    for target in (document, other):
        conn.execute(
            'INSERT INTO print_members (print_key, photo_key, project_id) VALUES (%s, %s, %s)',
            (target, key, world['a']),
        )
        conn.execute(OUTPUT, (world['a'], target, 'zip', 'done'))
    conn.execute('DELETE FROM print_documents WHERE print_key = %s', (document,))
    for table in ('print_members', 'print_outputs'):
        assert _count(conn, table, 'print_key = %s', (document,)) == 0
        assert _count(conn, table, 'print_key = %s', (other,)) == 1
    assert _count(conn, 'photos', 'photo_key = %s', (key,)) == 1


def test_a_deleted_entity_or_job_sets_the_document_reference_to_null(conn, world) -> None:
    entity = conn.execute(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'person') RETURNING entity_key",
        (world['a'],),
    ).fetchone()[0]
    job = make_job(conn, world['a'])
    document = _document(conn, world['a'])
    conn.execute(
        'UPDATE print_documents SET source_entity_key = %s, job_id = %s WHERE print_key = %s',
        (entity, job, document),
    )
    conn.execute('DELETE FROM entities WHERE entity_key = %s', (entity,))
    conn.execute('DELETE FROM jobs WHERE id = %s', (job,))
    assert conn.execute(
        'SELECT source_entity_key, job_id FROM print_documents WHERE print_key = %s', (document,)
    ).fetchone() == (None, None)


def test_deleting_a_project_removes_all_three_tables_rows(conn) -> None:
    project = make_project(conn, f'p12-gone-{uuid.uuid4().hex[:6]}')
    document = _document(conn, project)
    conn.execute(
        'INSERT INTO print_members (print_key, photo_key, project_id) VALUES (%s, %s, %s)',
        (document, photo(conn, project, 'p12-gone'), project),
    )
    conn.execute(OUTPUT, (project, document, 'pdf', 'done'))
    conn.execute('DELETE FROM projects WHERE id = %s', (project,))
    for table in sorted(plan.TABLES):
        assert _count(conn, table, 'project_id = %s', (project,)) == 0, table


def _snapshot(conn) -> dict[str, list[Any]]:
    queries = {
        'columns': (
            'SELECT table_name, column_name, data_type, is_nullable, column_default '
            "FROM information_schema.columns WHERE table_schema = 'public' ORDER BY 1, ordinal_position"
        ),
        'indexes': "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' ORDER BY 1",
        'constraints': (
            'SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint '
            "WHERE connamespace = 'public'::regnamespace ORDER BY 1, 2"
        ),
        'policies': 'SELECT tablename, policyname, qual, with_check FROM pg_policies ORDER BY 1, 2',
    }
    return {name: conn.execute(q).fetchall() for name, q in queries.items()}


def test_the_downgrade_drops_the_three_tables_and_up_down_up_is_the_same_schema(
    pg: PgDatabase,
) -> None:
    engine = pg.engine('owner')
    cfg = migrate.alembic_config()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        before = _snapshot(conn)
        with engine.connect() as connection:
            cfg.attributes['connection'] = connection
            command.downgrade(cfg, BASE_HEAD)
            connection.commit()
        down = _snapshot(conn)
        assert not plan.TABLES & {r[0] for r in down['columns']}
        assert not [r for r in down['policies'] if r[0] in plan.TABLES]
    engine.dispose()
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert _snapshot(conn) == before
