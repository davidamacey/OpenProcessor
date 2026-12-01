"""Bring a backup's database dump back into a PostgreSQL server, and count what came back (chapter 11).

Three functions, used by the verify (on the scratch server ``backup-verify-db``) and by the restore (on the live
server, behind its explicit flag):

* :func:`dump_to_scratch` writes the run's ``openprocessor.dump`` out of the repository into a scratch folder, after
  checking the folder has room. ``pg_restore -j`` reads a file, never a pipe (PostgreSQL 18 ``pg_restore``).
* :func:`restore_into` makes a database shaped like the live one, loads the dump into it as the server's superuser
  with ``pg_restore -j --exit-on-error``, runs ``ANALYZE`` and brings the schema to this build's head. The role
  bootstrap comes first: roles are cluster objects and are not in a dump (PostgreSQL 18 ``pg_dump``).
* :func:`count_tables` reads the exact row count of every table in one ``REPEATABLE READ`` transaction.

The order is the one the shell restore has always run (``scripts/lib/cli_db.sh``: roles, ``pg_restore`` as the
superuser, then the migrations); the roles and the migrations are the runner of ``scripts/db/migrate.py``, pointed at
another server through its settings. A dump whose schema revision this build does not know is refused before anything
is created: a newer dump must not be loaded by an older build. The live database is never named unless the caller
says so (``allow_live``).
"""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import subprocess  # nosec B404  pg_restore is started with a fixed argument list, never a shell
import uuid
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Final, Protocol

import psycopg
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL

from src.clients.restic import ResticError
from src.clients.storage.scratch import ScratchSpaceError, require_free_space
from src.config.database import CONNECT_TIMEOUT_S, MAINTENANCE_DATABASE, DatabaseSettings
from src.config.env import env_str
from src.core.logging import get_logger
from src.db import roles
from src.db.repos import backup_databases as databases
from src.db.schema_check import MIGRATIONS_DIR
from src.db.schema_upgrade import ROLES_LOCK, upgrade
from src.domain import backup_policy as policy
from src.services.backup import targets
from src.services.backup.runs import DUMP_FILENAME, write_pgpass


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from sqlalchemy.engine import Connection

    from src.db.repos.backup_runs import RunRow

logger = get_logger(__name__)

SCRATCH_HOST: Final = 'backup-verify-db'
SCRATCH_PORT: Final = 5432
SCRATCH_PASSWORD_FILE: Final = targets.BACKUP_SECRETS_DIR / 'verify_db_password'
"""The scratch server's superuser password: ``secrets/backup/verify_db_password``, made by ``backup init``."""
DUMP_TIMEOUT_S: Final = 2 * 3600.0
RESTORE_TIMEOUT_S: Final = 6 * 3600.0
DETAIL_CHARS: Final = 600
"""How much of ``pg_restore``'s complaint an error keeps (for the log, never for the page)."""
APPLICATION_NAME: Final = 'op-backup-restore'


class DumpRestoreError(Exception):
    """A dump could not be written out, loaded or counted. ``code`` is the served refusal, or ``None``."""

    code: str | None = None


class NotEnoughSpaceError(DumpRestoreError):
    """The scratch folder has too little room for the dump: nothing was written."""

    code = 'not_enough_space'


class SchemaTooNewError(DumpRestoreError):
    """The dump's schema revision is not in this build's migration chain: nothing was created."""

    code = 'schema_too_new'


class RestoreFailedError(DumpRestoreError):
    """``pg_restore`` or a step after it failed: the database that was made is left for the caller to drop."""


class LiveDatabaseError(DumpRestoreError):
    """The call names the live database (or its server) and did not ask for it."""


class DumpSource(Protocol):
    """The part of :class:`src.clients.restic.ResticClient` the dump needs."""

    def dump(self, snapshot: str, file: str, target: Path, *, timeout_s: float) -> None: ...


@dataclass(frozen=True)
class Server:
    """A PostgreSQL server a backup restores into: its address and superuser, in a :class:`DatabaseSettings`.

    ``bootstrap_roles`` is true when the server may not have the application's roles yet (a scratch server);
    the live server has them.
    """

    settings: DatabaseSettings
    bootstrap_roles: bool


def scratch_server(folder: Path) -> Server:
    """The scratch server ``backup-verify-db``, with the live settings' roles and passwords.

    The vector role's password file is not mounted into the backup worker, and a scratch server needs only some
    password for it: a random one is written into ``folder`` (mode 0600), which the caller removes.
    """
    live = DatabaseSettings.from_env()
    vector_file = folder / 'vector_password'
    descriptor = os.open(vector_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        handle.write(secrets.token_urlsafe(32) + '\n')
    settings = replace(
        live,
        host=SCRATCH_HOST,
        direct_host=SCRATCH_HOST,
        port=SCRATCH_PORT,
        super_password_file=SCRATCH_PASSWORD_FILE,
        vector_password_file=vector_file,
    )
    return Server(settings, bootstrap_roles=True)


@cache
def known_revisions() -> frozenset[str]:
    """Every schema revision of this build's migration chain."""
    script = ScriptDirectory(str(MIGRATIONS_DIR))
    return frozenset(str(s.revision) for s in script.walk_revisions())


def require_known_revision(schema_revision: str | None) -> None:
    """Refuse a dump whose schema revision this build does not know.

    Raises:
        SchemaTooNewError: the revision is absent, or not in this build's chain.
    """
    if schema_revision is None or schema_revision not in known_revisions():
        raise SchemaTooNewError(f'the dump is of schema revision {schema_revision!r}')


def _refuse_live(server: Server, database: str, *, allow_live: bool) -> None:
    if allow_live:
        return
    live = DatabaseSettings.from_env()
    if database == live.name:
        raise LiveDatabaseError(f'refusing to touch the live database {database!r}')
    if (server.settings.direct_host, server.settings.port) == (live.direct_host, live.port):
        raise LiveDatabaseError('refusing to touch the live server without allow_live')


def _conninfo(server: Server, database: str) -> str:
    settings = server.settings
    return psycopg.conninfo.make_conninfo(
        host=settings.direct_host,
        port=settings.port,
        dbname=database,
        user=settings.user('super'),
        password=settings.password('super'),
        sslmode=settings.sslmode,
        application_name=APPLICATION_NAME,
        connect_timeout=CONNECT_TIMEOUT_S,
    )


def _connect(server: Server, database: str) -> psycopg.Connection[Any]:
    return psycopg.connect(_conninfo(server, database), autocommit=True)


def open_maintenance(server: Server) -> psycopg.Connection[Any]:
    """An autocommit superuser connection to the server's maintenance database (to make and drop databases)."""
    return _connect(server, MAINTENANCE_DATABASE)


@contextlib.contextmanager
def open_database(server: Server, database: str) -> Iterator[Connection]:
    """A SQLAlchemy superuser connection to ``database`` that starts a ``REPEATABLE READ`` read-only transaction."""
    settings = server.settings
    url = URL.create(
        'postgresql+psycopg',
        username=settings.user('super'),
        password=settings.password('super'),
        host=settings.direct_host,
        port=settings.port,
        database=database,
        query={'sslmode': settings.sslmode, 'application_name': APPLICATION_NAME},
    )
    engine = create_engine(
        url,
        connect_args={'connect_timeout': CONNECT_TIMEOUT_S},
        hide_parameters=True,
        poolclass=pool.NullPool,
    )
    try:
        with engine.connect() as conn:
            conn.execution_options(isolation_level='REPEATABLE READ', postgresql_readonly=True)
            yield conn
    finally:
        engine.dispose()


# --- the dump out of the repository ----------------------------------------------------------------------


def dump_to_scratch(
    client: DumpSource, run: RunRow, folder: Path, *, timeout_s: float = DUMP_TIMEOUT_S
) -> Path:
    """Write the run's database dump into ``folder`` and return its path.

    The folder's free space is checked against the manifest's database size first (the dump is never larger than the
    database it came from). A failed ``restic dump`` can leave a partial file; it is removed here.

    Raises:
        ValueError: the run has no database snapshot.
        NotEnoughSpaceError: the folder has too little room; ``restic dump`` was not started.
        ResticError: restic could not read the dump (the partial file is gone).
    """
    if run.db_snapshot is None:
        raise ValueError('the run has no database snapshot')
    needed = int((run.manifest or {}).get('database_size_bytes') or 0)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        require_free_space(folder, needed)
    except ScratchSpaceError as exc:
        raise NotEnoughSpaceError(str(exc)) from exc
    target = folder / DUMP_FILENAME
    try:
        client.dump(run.db_snapshot, f'/{DUMP_FILENAME}', target, timeout_s=timeout_s)
    except (ResticError, OSError):
        target.unlink(missing_ok=True)
        raise
    return target


# --- the restore --------------------------------------------------------------------------------------


def restore_command(server: Server, database: str, dump: Path) -> list[str]:
    """The ``pg_restore`` argument list: the superuser, ``-j`` and ``--exit-on-error`` (PostgreSQL 18 ``pg_restore``:
    ``-j`` needs a file or a directory, and the default is to go on after an error), no password prompt."""
    settings = server.settings
    return [
        'pg_restore',
        '--host',
        settings.direct_host,
        '--port',
        str(settings.port),
        '--username',
        settings.user('super'),
        '--dbname',
        database,
        '--no-password',
        '--jobs',
        str(policy.RESTORE_JOBS),
        '--exit-on-error',
        str(dump),
    ]


def _bootstrap_roles(server: Server) -> None:
    """Create or refresh the application's roles on the server, under the runner's own lock."""
    with open_maintenance(server) as conn:
        conn.execute('SELECT pg_advisory_lock(%s, %s)', ROLES_LOCK)
        try:
            roles.ensure_roles(conn, server.settings)
        finally:
            conn.execute('SELECT pg_advisory_unlock(%s, %s)', ROLES_LOCK)


def _run_pg_restore(server: Server, database: str, dump: Path, timeout_s: float) -> None:
    folder = dump.parent / f'pgpass-{uuid.uuid4().hex}'
    folder.mkdir(mode=0o700)
    try:
        superuser = replace(
            server.settings,
            owner_user=server.settings.user('super'),
            owner_password_file=server.settings.super_password_file,
            name=database,
        )
        env = {
            'PATH': env_str('PATH'),
            'PGPASSFILE': str(write_pgpass(superuser, folder)),
            'PGSSLMODE': server.settings.sslmode,
            'PGCONNECT_TIMEOUT': str(CONNECT_TIMEOUT_S),
        }
        try:
            done = subprocess.run(  # nosec B603  fixed argument list, no shell, a timeout
                restore_command(server, database, dump),
                env=env,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RestoreFailedError(f'pg_restore ran longer than {timeout_s:.0f} s') from exc
        except OSError as exc:
            raise RestoreFailedError(f'pg_restore could not be started: {exc}') from exc
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if done.returncode != 0:
        detail = done.stderr.decode('utf-8', 'replace')[-DETAIL_CHARS:].strip()
        logger.warning('pg_restore_failed', exit_code=done.returncode, detail=detail)
        raise RestoreFailedError(f'pg_restore exited {done.returncode}: {detail}')


def restore_into(
    server: Server,
    database: str,
    dump: Path,
    spec: databases.DatabaseSpec,
    *,
    schema_revision: str | None,
    allow_live: bool = False,
    timeout_s: float = RESTORE_TIMEOUT_S,
) -> None:
    """Make ``database`` on ``server`` from ``spec`` and load ``dump`` into it, then bring it to this build's head.

    The database is not dropped on a failure: the caller owns it and drops it when it is done.

    Raises:
        SchemaTooNewError: ``schema_revision`` is not in this build's chain; nothing was created.
        LiveDatabaseError: ``database`` is the live one, or ``server`` is the live server, without ``allow_live``.
        RestoreFailedError: ``pg_restore`` failed or timed out.
    """
    require_known_revision(schema_revision)
    _refuse_live(server, database, allow_live=allow_live)
    if server.bootstrap_roles:
        _bootstrap_roles(server)
    with open_maintenance(server) as conn:
        databases.create_database(conn, database, spec)
    _run_pg_restore(server, database, dump, timeout_s)
    with _connect(server, database) as conn:
        databases.analyse(conn)
    upgrade(replace(server.settings, name=database))


def count_tables(server: Server, database: str, *, allow_live: bool = False) -> dict[str, int]:
    """The exact row count of every table of ``database``, read in one ``REPEATABLE READ`` transaction.

    The names are the manifest's (``public`` tables by bare name, others as ``schema.table``).

    Raises:
        LiveDatabaseError: ``database`` is the live one, or ``server`` is the live server, without ``allow_live``.
    """
    _refuse_live(server, database, allow_live=allow_live)
    with open_database(server, database) as conn:
        return databases.count_rows(conn)
