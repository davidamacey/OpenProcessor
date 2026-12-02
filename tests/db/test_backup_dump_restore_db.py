"""``dump_to_scratch``'s partner functions against a real server (pending the wave run: needs PostgreSQL 18 and
the PostgreSQL 18 client tools ``pg_dump`` and ``pg_restore`` on the PATH, as the API image has them).

A dump of the migrated test database is restored into a new database of the same server; the exact counts of every
table must be equal, the new database must keep the source's owner and collation, every object must keep its
own owner (the ``vec`` tables belong to ``op_vector``, the ``txt`` tables to ``op_text_owner``), and a dump whose
revision this build does not know must create nothing.
"""

from __future__ import annotations

import os
import subprocess
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _research_seed import make_project

from src.db.repos import backup_databases as databases
from src.services.backup import dump_restore
from src.services.backup.dump_restore import SchemaTooNewError, Server


if TYPE_CHECKING:
    from pathlib import Path

    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREFIX = 'op_verify_test_'
TIMEOUT_S = 300


def _server(pg: PgDatabase) -> Server:
    return Server(pg.settings, bootstrap_roles=False)


def _dump(pg: PgDatabase, target: Path) -> Path:
    env = {**os.environ, 'PGPASSWORD': pg.server.super_password}
    subprocess.run(  # nosec B603 B607  fixed argument list, the PostgreSQL client of the test host
        [
            'pg_dump',
            '--host',
            pg.server.host,
            '--port',
            str(pg.server.port),
            '--username',
            pg.server.super_user,
            '--dbname',
            pg.settings.name,
            '--format=custom',
            '--file',
            str(target),
        ],
        env=env,
        check=True,
        capture_output=True,
        timeout=TIMEOUT_S,
    )
    return target


def _seed(conn: Any) -> None:
    project = make_project(conn, f'vf-{uuid.uuid4().hex[:6]}')
    for i in range(5):
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test')",
            (project, uuid.uuid4(), uuid.uuid4().bytes, f'source/vf-{i}.jpg'),
        )


OWNERS_SQL = """
SELECT n.nspname, c.relname, c.relkind::text, c.relowner::regrole::text
  FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE n.nspname IN ('public', 'vec', 'txt') AND c.relkind IN ('r', 'p', 'S', 'v', 'm')
UNION ALL
SELECT n.nspname, p.proname || '(' || pg_get_function_identity_arguments(p.oid) || ')', 'f',
       p.proowner::regrole::text
  FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
 WHERE n.nspname IN ('public', 'vec', 'txt')
"""


def _owners(conninfo: str) -> dict[tuple[str, str, str], str]:
    with psycopg.connect(conninfo, autocommit=True) as conn:
        return {
            (schema, name, kind): owner for schema, name, kind, owner in conn.execute(OWNERS_SQL)
        }


def _revision(conn: Any) -> str:
    return str(conn.execute('SELECT version_num FROM alembic_version').fetchone()[0])


def test_a_dump_restored_into_a_new_database_has_equal_counts(
    pg_own: PgDatabase, tmp_path: Path
) -> None:
    pg = pg_own
    server = _server(pg)
    copy = f'{PREFIX}{uuid.uuid4().hex[:8]}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as source:
        _seed(source)
        revision = _revision(source)
    before = dump_restore.count_tables(server, pg.settings.name)
    assert before['photos'] == 5
    dump = _dump(pg, tmp_path / 'openprocessor.dump')
    with dump_restore.open_maintenance(server) as maintenance:
        spec = databases.read_spec(maintenance, pg.settings.name)
        assert spec is not None
        try:
            dump_restore.restore_into(server, copy, dump, spec, schema_revision=revision)
            after = dump_restore.count_tables(server, copy)
            assert databases.read_spec(maintenance, copy) == spec
        finally:
            databases.drop_database(maintenance, copy)
        assert databases.list_databases(maintenance, copy) == []
    assert after == before


def test_a_restore_gives_every_object_the_owner_it_had(pg_own: PgDatabase, tmp_path: Path) -> None:
    """The vector tables are made by ``op_vector`` and the text tables belong to ``op_text_owner``: the restore runs
    as the superuser and keeps the dump's owners (PostgreSQL 18 ``pg_restore``: owners are kept unless
    ``--no-owner``), so the application's grants and the definer functions still work on the restored copy."""
    pg = pg_own
    server = _server(pg)
    copy = f'{PREFIX}{uuid.uuid4().hex[:8]}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as source:
        revision = _revision(source)
        source.execute('CREATE TABLE vec.restore_owner_probe (id int)')
        source.execute('ALTER TABLE vec.restore_owner_probe OWNER TO op_vector')
    before = _owners(pg.conninfo('super'))
    assert before[('vec', 'restore_owner_probe', 'r')] == 'op_vector'
    assert before[('txt', 'item_box_text', 'r')] == 'op_text_owner'
    assert len(set(before.values())) > 2  # not a single owner for everything
    dump = _dump(pg, tmp_path / 'openprocessor.dump')
    with dump_restore.open_maintenance(server) as maintenance:
        spec = databases.read_spec(maintenance, pg.settings.name)
        assert spec is not None
        try:
            dump_restore.restore_into(server, copy, dump, spec, schema_revision=revision)
            after = _owners(pg.server.conninfo(copy))
        finally:
            databases.drop_database(maintenance, copy)
    assert after == before


def test_a_dump_of_a_newer_revision_creates_no_database(pg_own: PgDatabase, tmp_path: Path) -> None:
    pg = pg_own
    server = _server(pg)
    copy = f'{PREFIX}{uuid.uuid4().hex[:8]}'
    dump = _dump(pg, tmp_path / 'openprocessor.dump')
    with dump_restore.open_maintenance(server) as maintenance:
        spec = databases.read_spec(maintenance, pg.settings.name)
        assert spec is not None
        with pytest.raises(SchemaTooNewError):
            dump_restore.restore_into(
                server, copy, dump, spec, schema_revision='9999_from_the_future'
            )
        assert databases.list_databases(maintenance, PREFIX) == []


def test_a_failed_restore_leaves_a_database_the_caller_can_drop(
    pg_own: PgDatabase, tmp_path: Path
) -> None:
    pg = pg_own
    server = _server(pg)
    copy = f'{PREFIX}{uuid.uuid4().hex[:8]}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as source:
        revision = _revision(source)
    dump = _dump(pg, tmp_path / 'openprocessor.dump')
    dump.write_bytes(dump.read_bytes()[: dump.stat().st_size // 2])  # a truncated dump
    with dump_restore.open_maintenance(server) as maintenance:
        spec = databases.read_spec(maintenance, pg.settings.name)
        assert spec is not None
        try:
            with pytest.raises(dump_restore.RestoreFailedError):
                dump_restore.restore_into(server, copy, dump, spec, schema_revision=revision)
            assert databases.list_databases(maintenance, copy) == [copy]
        finally:
            databases.drop_database(maintenance, copy)
        assert databases.list_databases(maintenance, copy) == []
