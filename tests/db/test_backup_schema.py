"""Revision 0034_library_backup on a real PostgreSQL (pending the wave run): the application role's rights, the
checks, the keys, the cascades and the widened lists.

``tests/storage/test_backup_schema_offline.py`` renders the SQL against the plan; the catalogue comparisons are in
``test_schema_matches_plan.py`` and the migrate and drift checks in ``test_migrations.py``. This file proves
the application role reads and writes both tables with no project bound, each check refuses a bad row, a
repository URL with a credential in it is refused, a delete cascades or sets null as planned, the snapshot is
unique per target, and the revision goes down and up again.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import as_app
from _research_seed import make_job
from alembic import command
from psycopg import errors

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS_HEAD = '0032_understanding_indexes'


@pytest.fixture(scope='module')
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        yield connection


def _target(conn, **columns: Any) -> int:
    values = {
        'name': f'bk-{uuid.uuid4().hex[:8]}',
        'kind': 'local',
        'repository': '/backup/local/repository',
        **columns,
    }
    return conn.execute(
        f'INSERT INTO backup_targets ({", ".join(values)}) '  # nosec B608
        f'VALUES ({", ".join(["%s"] * len(values))}) RETURNING target_key',
        tuple(values.values()),
    ).fetchone()[0]


def _run(conn, target: int, **columns: Any) -> int:
    values = {
        'run_id': uuid.uuid4(),
        'target_key': target,
        'kind': 'backup',
        'status': 'running',
        **columns,
    }
    return conn.execute(
        f'INSERT INTO backup_runs ({", ".join(values)}) '  # nosec B608
        f'VALUES ({", ".join(["%s"] * len(values))}) RETURNING run_key',
        tuple(values.values()),
    ).fetchone()[0]


def test_the_application_role_reads_and_writes_both_tables_with_no_project_bound(conn) -> None:
    with as_app(conn, None) as app:
        key = _target(app)
        run = _run(app, key)
        app.execute("UPDATE backup_runs SET status = 'succeeded' WHERE run_key = %s", (run,))
        assert app.execute(
            'SELECT count(*) FROM backup_targets WHERE target_key = %s', (key,)
        ).fetchone() == (1,)
        app.execute('DELETE FROM backup_targets WHERE target_key = %s', (key,))
        assert app.execute(
            'SELECT count(*) FROM backup_runs WHERE run_key = %s', (run,)
        ).fetchone() == (0,)


def test_a_new_target_has_the_planned_defaults_and_its_own_wire_id(conn) -> None:
    key = _target(conn)
    row = conn.execute(
        'SELECT enabled, time_zone, schedule_hour, every_hours, keep_daily, keep_weekly, keep_monthly, '
        'include_originals, include_state_files, include_promoted_models, include_install_files, '
        'include_sources, verify_every_days, check_next_group, check_groups, target_id IS NOT NULL '
        'FROM backup_targets WHERE target_key = %s',
        (key,),
    ).fetchone()
    assert row == (True, 'UTC', 3, 24, 14, 8, 12, False, True, True, False, [], 7, 1, 28, True)


@pytest.mark.parametrize(
    'bad',
    [
        {'name': 'Upper'},
        {'name': '-lead'},
        {'name': 'a' * 33},
        {'name': ''},
        {'kind': 'ftp'},
        {'repository': 'rest:https://user:secret@host:8000/repo'},
        {'repository': 's3:https://key:secret@s3.example.net/bucket'},
        {'schedule_hour': 24},
        {'schedule_hour': -1},
        {'every_hours': 0},
        {'every_hours': 169},
        {'keep_daily': -1},
        {'keep_weekly': 1001},
        {'keep_monthly': 1001},
        {'verify_every_days': 0},
        {'verify_every_days': 366},
        {'check_groups': 0},
        {'check_next_group': 0},
        {'check_next_group': 29},
    ],
)
def test_a_target_the_checks_refuse_is_not_stored(conn, bad: dict[str, Any]) -> None:
    with pytest.raises(errors.CheckViolation):
        _target(conn, **bad)


def test_a_name_is_unique_and_a_good_repository_with_an_at_sign_in_a_path_is_kept(conn) -> None:
    name = f'bk-{uuid.uuid4().hex[:8]}'
    _target(conn, name=name, repository='/srv/me@home/repository')
    with pytest.raises(errors.UniqueViolation):
        _target(conn, name=name)


def test_a_run_the_checks_refuse_is_not_stored(conn) -> None:
    key = _target(conn)
    with pytest.raises(errors.CheckViolation):
        _run(conn, key, kind='erase')
    with pytest.raises(errors.CheckViolation):
        _run(conn, key, status='done')
    with pytest.raises(errors.ForeignKeyViolation):
        _run(conn, 2_000_000_000)


def test_a_snapshot_is_unique_per_target_and_a_run_without_one_is_not_limited(conn) -> None:
    first, second = _target(conn), _target(conn)
    _run(conn, first, db_snapshot='abc123')
    _run(conn, second, db_snapshot='abc123')
    with pytest.raises(errors.UniqueViolation):
        _run(conn, first, db_snapshot='abc123')
    _run(conn, first)
    _run(conn, first)


def test_a_run_goes_with_its_target_and_keeps_its_row_when_its_job_goes(conn) -> None:
    key = _target(conn)
    job = make_job(conn, None)
    run = _run(conn, key, job_id=job)
    conn.execute('DELETE FROM jobs WHERE id = %s', (job,))
    assert conn.execute('SELECT job_id FROM backup_runs WHERE run_key = %s', (run,)).fetchone() == (
        None,
    )
    conn.execute('DELETE FROM backup_targets WHERE target_key = %s', (key,))
    assert conn.execute(
        'SELECT count(*) FROM backup_runs WHERE run_key = %s', (run,)
    ).fetchone() == (0,)


def test_the_backup_queue_can_be_held_and_a_queue_outside_the_build_cannot(conn) -> None:
    with pytest.raises(errors.CheckViolation):
        conn.execute("INSERT INTO queue_controls (queue) VALUES ('not_a_queue')")
    conn.execute("INSERT INTO queue_controls (queue) VALUES ('backup') ON CONFLICT DO NOTHING")
    conn.execute("DELETE FROM queue_controls WHERE queue = 'backup'")


def test_an_apple_photos_item_is_accepted_as_an_import_source(conn) -> None:
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            'INSERT INTO library_import_items (project_id, source_kind, subject_kind, source_ref, photo_key, '
            "fields) VALUES (gen_random_uuid(), 'google_photos', 'photo', 'r', NULL, '{}')"
        )
    # the source check is the one that refuses: an unknown source fails before the project is looked up
    # only if the check runs first, so the accepted word is proved through the catalogue instead
    definition = conn.execute(
        'SELECT pg_get_constraintdef(oid) FROM pg_constraint '
        "WHERE conname = 'ck_library_import_items_source_kind'"
    ).fetchone()[0]
    assert "'apple_photos'" in definition


def test_down_then_up_leaves_the_same_schema_and_a_held_backup_queue_does_not_block_it(
    pg: PgDatabase, conn
) -> None:
    conn.execute(
        "INSERT INTO queue_controls (queue, paused_at) VALUES ('backup', now()) ON CONFLICT DO NOTHING"
    )
    before = _catalogue(conn)
    engine = pg.engine('owner')
    config = migrate.alembic_config()
    with engine.connect() as connection:
        config.attributes['connection'] = connection
        command.downgrade(config, PREVIOUS_HEAD)
        connection.commit()
    engine.dispose()
    assert conn.execute(
        "SELECT to_regclass('backup_runs'), to_regclass('backup_targets')"
    ).fetchone() == (
        None,
        None,
    )
    assert conn.execute(
        "SELECT count(*) FROM queue_controls WHERE queue = 'backup'"
    ).fetchone() == (0,)
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert _catalogue(conn) == before


def _catalogue(conn) -> list[Any]:
    return (
        conn.execute(
            'SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint '
            "WHERE conrelid::regclass::text IN ('backup_targets', 'backup_runs', 'queue_controls', "
            "'library_import_items') ORDER BY 1, 2"
        ).fetchall()
        + conn.execute(
            "SELECT tablename, indexname, indexdef FROM pg_indexes WHERE tablename LIKE 'backup\\_%' ORDER BY 1, 2"
        ).fetchall()
    )
