"""``0091_phone_uploads`` on a PostgreSQL 18 (pending the wave run): the checks refuse what the plan says, the content
key is one row, a forgotten phone keeps its live rows, row-level security scopes the table as the application role, and
the downgrade and the upgrade again leave the schema as it was.

``.venv/bin/python -m pytest tests/db/test_migration_0091.py -m db``
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import as_app
from _item_read_support import new_project
from alembic import command
from psycopg import errors

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0090_export_template_kind'


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _device(conn: psycopg.Connection[Any], project: uuid.UUID) -> int:
    row = conn.execute(
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, gen_random_uuid(), gen_random_uuid(), 'phone', 'ios', '26.1', '1.0') "
        'RETURNING device_key',
        (project,),
    ).fetchone()
    assert row is not None
    return row[0]


def _upload(
    conn: psycopg.Connection[Any], project: uuid.UUID, tag: int, **changed: Any
) -> psycopg.Cursor[Any]:
    values: dict[str, Any] = {
        'role': 'original',
        'sha': bytes([tag]) * 32,
        'imohash': 'a' * 32,
        'size': 10,
        'image': uuid.uuid4(),
        'of': None,
        'state': 'queued',
        'code': None,
        'crashes': 0,
        'device': None,
        **changed,
    }
    return conn.execute(
        'INSERT INTO phone_uploads (project_id, device_key, role, content_sha256, imohash, size_bytes, kept_key, '
        'image_id, of_image_id, state, last_error_code, crashes) '
        "VALUES (%(p)s, %(device)s, %(role)s, %(sha)s, %(imohash)s, %(size)s, 'k', %(image)s, %(of)s, "
        '%(state)s, %(code)s, %(crashes)s)',
        {'p': project, **values},
    )


@pytest.mark.parametrize(
    'changed',
    [
        {'role': 'sidecar'},
        {'sha': b'short'},
        {'imohash': 'XYZ'},
        {'size': 0},
        {'state': 'stored'},
        {'image': None},  # an original names its id
        {
            'role': 'motion',
            'image': uuid.uuid4(),
            'of': uuid.uuid4(),
        },  # a member names none of its own
        {'role': 'motion', 'image': None, 'of': None},  # a member names its original
        {'role': 'original', 'of': uuid.uuid4()},
        {'role': 'motion', 'image': None, 'of': uuid.uuid4(), 'state': 'waiting', 'crashes': 4},
        {'state': 'failed'},  # a refusal names its code
    ],
)
def test_the_checks_refuse_what_the_plan_names(pg: PgDatabase, changed: dict[str, Any]) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        with pytest.raises(errors.CheckViolation):
            _upload(conn, project, 1, **changed)


def test_a_waiting_original_is_refused_and_a_waiting_member_is_not(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        with pytest.raises(errors.CheckViolation):
            _upload(conn, project, 1, state='waiting')
        _upload(conn, project, 2, role='motion', image=None, of=uuid.uuid4(), state='waiting')


def test_one_row_holds_a_content_per_role_and_one_live_original_holds_an_image_id(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        image = uuid.uuid4()
        _upload(conn, project, 1, image=image)
        with pytest.raises(errors.UniqueViolation) as same_content:
            _upload(conn, project, 1)
        assert same_content.value.diag.constraint_name == 'uq_phone_uploads_content'
        with pytest.raises(errors.UniqueViolation) as same_id:
            _upload(conn, project, 2, image=image)
        assert same_id.value.diag.constraint_name == 'uq_phone_uploads_original_id'
        # the same bytes as another part of the photo, and another project's identical bytes, are other rows
        _upload(conn, project, 1, role='motion', image=None, of=image)
        other = new_project(conn)
        _upload(conn, other, 1, image=image)


def test_a_forgotten_phone_keeps_its_rows_with_no_device(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        device = _device(conn, project)
        _upload(conn, project, 1, device=device)
        conn.execute('DELETE FROM phone_devices WHERE device_key = %s', (device,))
        assert conn.execute(
            'SELECT count(*), count(device_key) FROM phone_uploads WHERE project_id = %s',
            (project,),
        ).fetchone() == (1, 0)


def test_a_deleted_project_takes_its_rows(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        _upload(conn, project, 1)
        conn.execute('DELETE FROM projects WHERE id = %s', (project,))
        assert conn.execute(
            'SELECT count(*) FROM phone_uploads WHERE project_id = %s', (project,)
        ).fetchone() == (0,)


def test_the_table_shows_a_project_only_its_own_rows_as_the_application_role(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a, b = new_project(conn), new_project(conn)
        for project in (a, b):
            _upload(conn, project, 1)
        with as_app(conn, a) as app:
            assert app.execute('SELECT count(*) FROM phone_uploads').fetchone() == (1,)
        with as_app(conn, uuid.uuid4()) as app:
            assert app.execute('SELECT count(*) FROM phone_uploads').fetchone() == (0,)
        with as_app(conn, a) as app, pytest.raises(errors.InsufficientPrivilege):
            _upload(app, b, 9)


def test_the_downgrade_drops_the_table_and_the_upgrade_again_restores_it(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute("SELECT to_regclass('phone_uploads')").fetchone() == (None,)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    migrate.check(pg_own.settings)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute("SELECT to_regclass('phone_uploads')").fetchone() != (None,)
