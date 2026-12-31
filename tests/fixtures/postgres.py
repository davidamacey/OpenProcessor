"""The test PostgreSQL for the ``db`` tier.

One testcontainers PostgreSQL per test process: a plain run starts one, and under xdist every
worker starts its own on first use (``pg_server``); a CI service container, or any server you have,
is used instead through ``OP_TEST_DATABASE_URL`` (every worker then shares it). Each process
migrates its own template database once, with the same runner production uses (roles, advisory lock,
Alembic, grants), and each test module gets a fresh copy of it.

When a database is needed and none can be reached the fixture raises
:class:`DatabaseUnavailable`; it never skips, so a green ``-m db`` run proves something ran.
"""

from __future__ import annotations

import asyncio
import itertools
import os
import re
import sys
import uuid
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import greenlet
import psycopg
import pytest
from fixtures import db_xdist_grouping, seed_cache, seed_policy
from fixtures.containers import DOCKER_CLIENT, on_loopback, remove_container
from fixtures.seed_timeout import seed_setup_budget
from psycopg import sql
from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import Session

from scripts.db import migrate
from src.config.database import DatabaseSettings


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import FrameType

    from sqlalchemy.engine import Connection
    from sqlalchemy.ext.asyncio import AsyncEngine
    from sqlalchemy.pool import PoolResetState

# The product's own PostgreSQL (docker/postgres: the pinned pgvector image plus VectorChord), the image
# of the postgres service in docker-compose.yml. It is built, not pulled: ``ensure_postgres_image``
# builds it under this local tag before the first container starts (Docker's layer cache makes a
# rebuild of an unchanged Dockerfile a no-op), and the CI ``db`` job builds it the same way first.
POSTGRES_IMAGE = 'openprocessor-postgres:test'
POSTGRES_CONTEXT = Path(__file__).resolve().parents[2] / 'docker' / 'postgres'
BUILD_TIMEOUT_S = 600
IMAGE_BUILT_ENV = 'OP_TEST_POSTGRES_IMAGE_BUILT'
"""Set (``1``) by a runner that has already put the image under ``POSTGRES_IMAGE``: no process builds it again.
A second builder gives the same Dockerfile another image id (the round's is BuildKit's, the Docker SDK's build is
the classic builder's) and moves the tag to it, away from the image the seed server runs, and
``seed_cache.choose_cache_server`` then refuses the seed server: in the rounds up to 22 Dec 2026 every worker built
every seed for itself, on an image that was not the round's."""
# The server's start-up, as the postgres service of docker-compose.yml where it shapes a plan or
# a limit (``random_page_cost``, ``max_connections``, ``shared_buffers``, ``shm_size``, below), and the
# settings PostgreSQL's own guide gives for a database that may be lost
# (https://www.postgresql.org/docs/18/non-durability.html): the data directory in memory
# (``with_tmpfs_mount``, https://testcontainers-python.readthedocs.io/en/latest/core/README.html),
# no fsync, no full-page writes. Seeding a library at 100,000 photos is WAL traffic, and every
# ``DROP DATABASE`` (one per module) makes the server run an immediate checkpoint and wait for it
# (``CheckpointDone``): on a disk those flushed every worker's dirty pages and the workers waited on
# one another (``WALWrite``, ``WalSync``) until connections timed out. ``synchronous_commit`` stays on:
# with it off VACUUM cannot mark the pages of a table it has just seen loaded all-visible (the commit
# record is not yet flushed), the visibility map stays empty, and the plan tests that expect an
# index-only scan get a sequential one.
#
# ``scram_iterations=1``: a connection costs 16 ms of which 10 ms is hashing the password with the
# default 4,096 iterations, and the services under test open one per transaction; it applies only to
# passwords set from now on (https://www.postgresql.org/docs/18/runtime-config-connection.html), which
# is why ``pg_server`` sets the superuser's again. ``maintenance_work_mem`` serves the VACUUM and the
# index builds of the seeds (https://www.postgresql.org/docs/18/populate.html). ``wal_level=minimal``
# logs no row data for a relation created or rewritten in the same transaction (index builds,
# TRUNCATE) and needs ``max_wal_senders=0``, or the server refuses to start
# (https://www.postgresql.org/docs/18/runtime-config-wal.html); nothing under tests/, src/ or scripts/
# uses replication, slots, archiving or logical decoding.
#
# The data directory is RAM, so the WAL is RAM too, and ``max_wal_size`` is how much of it the server
# keeps before it checkpoints and recycles segments. At 8 GB (a size meant for a disk) one worker
# seeding the 500,000-photo plan libraries held 5.7 GB of WAL on top of 3 GB of data (measured on
# 3 test files, two workers: 9.3 GB for one container); two such servers fill a 16 GB hosted runner,
# which GitHub then shuts down ("The runner has received a shutdown signal", exit 143). 1 GB keeps
# the WAL small, and a checkpoint on tmpfs is a copy in memory, so it stalls no worker.
# ``shm_size``: dynamic shared memory is POSIX shared memory, the container's /dev/shm (Docker's default is 64 MB;
# https://www.postgresql.org/docs/18/runtime-config-resource.html, ``dynamic_shared_memory_type``). A parallel
# index build takes one segment of ``maintenance_work_mem`` from it (1GB below; pgvector asks for ``--shm-size`` at
# least that for parallel HNSW builds, https://github.com/pgvector/pgvector#docker). At 256m the plan tests'
# ``CREATE INDEX ... USING hnsw`` failed with "could not resize shared memory segment to 1070632704 bytes: No space
# left on device" (round of 17 Dec 2026, 15 tests). A worker is one process with one container and runs one test at
# a time, so the need is one build segment (1GB) plus the segments of a parallel query (``work_mem`` per worker,
# well under 1GB): 2g. The size is a limit, not a reservation: a tmpfs takes memory only for what is in it
# (https://docs.docker.com/reference/compose-file/services/#shm_size), and the data directory (``with_tmpfs_mount``)
# is the larger use. The persistent seed server, which all workers share, is sized per worker in
# docker/test/compose.seed.yml.
SHM_SIZE = '2g'
PG_VOLUME = '/var/lib/postgresql'
DATA_SIZE = 'size=24g'
"""The mount option of a data directory in memory (testcontainers hands it to Docker as it is), the most it may hold: the
seeds up to ``seed_cache.OWN_SERVER_CACHE_GB``, a build and a copy of the largest (4.6 GiB each) and the WAL. A server that
runs away fails its own tests and not the host."""
DATA_ON_DISK_ENV = 'OP_TEST_PG_ON_DISK'
"""Set to ``1`` on a host with too little memory for the data directories (a CI runner, 16 GB): they are then the
image's own anonymous volume on Docker's disk (https://docs.docker.com/engine/storage/volumes/#named-and-anonymous-volumes),
which goes with the container."""
SERVER_COMMAND = [
    'postgres',
    '-c',
    'random_page_cost=1.1',
    '-c',
    'max_connections=400',
    '-c',
    'shared_buffers=512MB',
    '-c',
    # VectorChord must be loaded at start (CREATE EXTENSION vchord refuses otherwise); the list is
    # the one docker-compose.yml preloads.
    'shared_preload_libraries=vchord,pg_stat_statements,auto_explain',
    '-c',
    'fsync=off',
    '-c',
    'full_page_writes=off',
    '-c',
    'max_wal_size=1GB',
    '-c',
    'checkpoint_timeout=1h',
    '-c',
    'scram_iterations=1',
    '-c',
    'maintenance_work_mem=1GB',
    '-c',
    'wal_level=minimal',
    '-c',
    'max_wal_senders=0',
]
URL_ENV = 'OP_TEST_DATABASE_URL'
_PASSWORDS = {
    'app': 'op-test-app-password',
    'owner': 'op-test-owner-password',
    'super': 'op-test-super-password',
    'vector': 'op-test-vector-password',
}
_CONNECT_TIMEOUT_S = 5
# Database names carry this per-process token: two sessions on one shared server (OP_TEST_DATABASE_URL)
# must not drop each other's template or collide on a copy.
_RUN_ID = uuid.uuid4().hex[:8]


class DatabaseUnavailable(RuntimeError):  # noqa: N818  # named for the condition, not as an error class
    """The ``db`` tier needs a PostgreSQL and none can be reached."""


class SeedServerRefusedWarning(UserWarning):
    """``OP_TEST_SEED_SERVER_URL`` is set and this process builds its seeds in its own server."""


@dataclass(frozen=True)
class PgServer:
    host: str
    port: int
    super_user: str
    super_password: str
    container: Any = field(default=None, compare=False, repr=False)
    """The testcontainers container when the server is one of this run's own, else ``None`` (a server
    named by ``OP_TEST_DATABASE_URL``): the PostgreSQL 18 client tools run inside it, so the host needs none."""

    def conninfo(self, dbname: str = 'postgres') -> str:
        return psycopg.conninfo.make_conninfo(
            host=self.host,
            port=self.port,
            dbname=dbname,
            user=self.super_user,
            password=self.super_password,
            connect_timeout=_CONNECT_TIMEOUT_S,
        )


def ensure_postgres_image() -> str:
    """Build ``POSTGRES_IMAGE`` from ``docker/postgres`` and return its tag (testcontainers'
    ``DockerImage``, https://testcontainers-python.readthedocs.io/en/latest/core/README.html), or return the tag
    as it is when the runner has built it (``IMAGE_BUILT_ENV``)."""
    if os.environ.get(IMAGE_BUILT_ENV) == '1':
        return POSTGRES_IMAGE
    from testcontainers.core.image import DockerImage

    DockerImage(
        path=POSTGRES_CONTEXT, tag=POSTGRES_IMAGE, clean_up=False, timeout=BUILD_TIMEOUT_S
    ).build()
    return POSTGRES_IMAGE


class _ContainerHolder:
    """Owns one testcontainers PostgreSQL: a process's own, or the events server's."""

    def __init__(self) -> None:
        self.container: Any = None
        self.server: PgServer | None = None
        self.error: str | None = None

    def start(self) -> None:
        container: Any = None
        try:
            from testcontainers.community.postgres import PostgresContainer

            image = ensure_postgres_image()
            container = PostgresContainer(
                image,
                username='op_super',
                password=_PASSWORDS['super'],
                dbname='postgres',
                driver=None,
                shm_size=SHM_SIZE,
                docker_client_kw=DOCKER_CLIENT,
            ).with_command(SERVER_COMMAND)
            on_loopback(container, 5432)
            if os.environ.get(DATA_ON_DISK_ENV) != '1':
                container = container.with_tmpfs_mount(PG_VOLUME, size=DATA_SIZE)
            container.start()
        except Exception as exc:  # any start failure is reported as unavailable
            self.error = f'cannot start the test PostgreSQL container: {type(exc).__name__}: {exc}'
            if container is not None:
                # What DockerContainer.__enter__ does when start() raises; calling start()
                # directly skips it, and a container that came up but failed its readiness wait
                # would stay on the host.
                try:
                    container.stop()
                except Exception as stop_exc:  # the start failure stays the reported cause
                    self.error += f' (and it could not be removed: {stop_exc})'
            return
        self.container = container
        self.server = PgServer(
            host=container.get_container_host_ip(),
            port=int(container.get_exposed_port(5432)),
            super_user='op_super',
            super_password=_PASSWORDS['super'],
            container=container,
        )

    def stop(self) -> None:
        if self.container is not None:
            with seed_setup_budget():
                remove_container(self.container)
            self.container = None


def _server_from_url(url: str) -> PgServer:
    u = make_url(url.replace('postgresql+psycopg://', 'postgresql://', 1))
    if u.host is None or u.username is None or u.password is None:
        msg = f'{URL_ENV} must carry host, user and password: {u!r}'
        raise DatabaseUnavailable(msg)
    return PgServer(u.host, u.port or 5432, u.username, u.password)


@pytest.fixture(scope='session')
def pg_server() -> Iterator[PgServer]:
    """This process's server, reachable and verified: the one ``OP_TEST_DATABASE_URL`` names, else
    a container of its own, started on first use and removed at the end of the session.

    Under xdist every worker is its own process and so has its own container: one server for all of
    them was measured slower, and its WAL, checkpoints and connection limit stalled every worker
    when one of them seeded a large library. A run that selects no db test starts none."""
    holder: _ContainerHolder | None = None
    if url := os.environ.get(URL_ENV):
        server = _server_from_url(url)
    else:
        holder = _ContainerHolder()
        with seed_setup_budget():
            holder.start()
        if holder.server is None:
            raise DatabaseUnavailable(holder.error or 'no PostgreSQL available')
        server = holder.server
    try:
        try:
            with psycopg.connect(server.conninfo()):
                pass
        except psycopg.OperationalError as exc:
            msg = f'the test PostgreSQL at {server.host}:{server.port} is unreachable: {exc}'
            raise DatabaseUnavailable(msg) from exc
        if holder is not None:
            # the image's entrypoint set it with 4,096 iterations, before scram_iterations=1 applied
            _run_as_super(
                server,
                sql.SQL('ALTER ROLE {} PASSWORD {}').format(
                    sql.Identifier(server.super_user), sql.Literal(server.super_password)
                ),
            )
        yield server
    finally:
        if holder is not None:
            holder.stop()


def _run_as_super(server: PgServer, statement: sql.SQL | sql.Composed) -> None:
    with psycopg.connect(server.conninfo(), autocommit=True) as conn:
        conn.execute(statement)


@dataclass(frozen=True)
class PgDatabase:
    """One migrated, throwaway database and the three ways to reach it."""

    server: PgServer
    settings: DatabaseSettings
    passwords: Mapping[str, str] = field(default_factory=lambda: dict(_PASSWORDS))
    """Per role; the throwaway databases use the test passwords, the gate's seeded one its own."""
    seed: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    """The handle of the seed this database is a copy of (``fixtures.seed_cache``), read-only; empty when
    the database is not a seeded copy."""

    def url(self, role: str) -> URL:
        user = self.server.super_user if role == 'super' else self.settings.user(role)
        password = self.server.super_password if role == 'super' else self.passwords[role]
        return URL.create(
            'postgresql+psycopg',
            username=user,
            password=password,
            host=self.server.host,
            port=self.server.port,
            database=self.settings.name,
        )

    def engine(self, role: str = 'app', **kwargs: Any) -> Engine:
        return create_engine(self.url(role), **kwargs)

    def environ(self) -> dict[str, str]:
        """The OP_DB_* variables that point a process at this database."""
        s = self.settings
        return {
            'OP_DB_HOST': s.host,
            'OP_DB_DIRECT_HOST': s.direct_host,
            'OP_DB_PORT': str(s.port),
            'OP_DB_NAME': s.name,
            'OP_DB_APP_PASSWORD_FILE': str(s.app_password_file),
            'OP_DB_OWNER_PASSWORD_FILE': str(s.owner_password_file),
            'OP_DB_SUPER_PASSWORD_FILE': str(s.super_password_file),
            'OP_DB_VECTOR_PASSWORD_FILE': str(s.vector_password_file),
        }

    def conninfo(self, role: str = 'app') -> str:
        u = self.url(role)
        return psycopg.conninfo.make_conninfo(
            host=u.host, port=u.port, dbname=u.database, user=u.username, password=u.password
        )


def _settings_for(server: PgServer, dbname: str, secrets: Path) -> DatabaseSettings:
    # The superuser password is the server's own: a server named by OP_TEST_DATABASE_URL has its own.
    passwords = {**_PASSWORDS, 'super': server.super_password}
    files = {}
    for role, password in passwords.items():
        path = secrets / f'{role}_password'
        path.write_text(password)
        files[role] = path
    return replace(
        DatabaseSettings.from_env(),
        host=server.host,
        direct_host=server.host,
        port=server.port,
        name=dbname,
        sslmode='prefer',
        app_password_file=files['app'],
        owner_password_file=files['owner'],
        super_password_file=files['super'],
        vector_password_file=files['vector'],
    )


@pytest.fixture(scope='session')
def _pg_template(
    pg_server: PgServer, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[PgServer, str, Path]]:
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    template = f'op_template_{_RUN_ID}_{worker}'
    # Under pytest's base temp, which pytest prunes, so a killed worker leaves no password files behind.
    secrets = tmp_path_factory.mktemp('pg-secrets')
    _run_as_super(
        pg_server,
        sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(sql.Identifier(template)),
    )
    _run_as_super(pg_server, sql.SQL('CREATE DATABASE {}').format(sql.Identifier(template)))
    migrate.upgrade(_settings_for(pg_server, template, secrets), super_user=pg_server.super_user)
    yield pg_server, template, secrets
    _run_as_super(
        pg_server,
        sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(sql.Identifier(template)),
    )


class UnscopedReadError(AssertionError):
    """The application ran a statement on a row-level-secured table in a transaction with no scope."""


@dataclass(frozen=True)
class _Protected:
    """What the guard needs to know about one database: its forced-RLS tables and bypass roles."""

    pattern: re.Pattern[str]
    bypass_roles: frozenset[str]


# Keyed by database name; filled by the ``pg`` fixture, so a database the tests did not build
# (and every non-db test) is never guarded.
_PROTECTED: dict[str, _Protected] = {}
_APPLIES_SCOPE = 'op_bind_scope('  # the statement ``src.db.session`` runs after each begin
_SCOPED_KEY = 'op_test_scope_applied'
_SKIPPED_MODULES = ('sqlalchemy', 'asyncio', 'greenlet', 'fixtures.postgres', 'src.db.session')


def _read_protected(conninfo: str) -> _Protected:
    """The forced-RLS tables and the roles that bypass RLS, read once from the catalogs.

    ``relforcerowsecurity`` is what makes a policy bind the owning role too; the application role
    owns nothing, but a table without it would not be protected for the owner's own code.
    https://www.postgresql.org/docs/18/catalog-pg-class.html
    """
    with psycopg.connect(conninfo, autocommit=True) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                'SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
                "WHERE c.relforcerowsecurity AND c.relkind IN ('r', 'p') "
                "AND n.nspname NOT IN ('pg_catalog', 'information_schema')"
            )
        ]
        bypass = frozenset(
            row[0]
            for row in conn.execute('SELECT rolname FROM pg_roles WHERE rolbypassrls OR rolsuper')
        )
    assert tables, 'no table has forced row-level security: the guard would protect nothing'
    names = '|'.join(re.escape(name) for name in sorted(tables, key=len, reverse=True))
    return _Protected(
        re.compile(rf'(?<![\w.])(?:public\.)?"?({names})"?(?!\w)', re.IGNORECASE), bypass
    )


def _frame_chain(frame: FrameType | None) -> Iterator[FrameType]:
    while frame is not None:
        yield frame
        frame = frame.f_back


def _stack_frames() -> Iterator[FrameType]:
    """This greenlet's frames, then the suspended frames of the greenlets awaiting it.

    A statement the app awaits runs inside a SQLAlchemy greenlet whose own stack stops at the
    session; the awaiting coroutine is in the parent greenlet.
    """
    yield from _frame_chain(sys._getframe(1))
    parent = greenlet.getcurrent().parent
    while parent is not None:
        yield from _frame_chain(parent.gr_frame)
        parent = parent.parent


def _callers() -> str:
    """The nearest application frame, and the nearest one outside ``src.db`` (the service)."""
    nearest = outside = None
    for frame in _stack_frames():
        module = frame.f_globals.get('__name__', '')
        if module.startswith(_SKIPPED_MODULES) or not module.startswith('src.'):
            continue
        here = f'{module}:{frame.f_lineno}'
        nearest = nearest or here
        if not module.startswith('src.db.'):
            outside = here
            break
    return f'{nearest or "no src frame"}, called from {outside or "no service frame"}'


def _mark_transaction_begin(conn: Connection) -> None:
    conn.info[_SCOPED_KEY] = False


def _refuse_unscoped_read(
    conn: Connection, _cursor: object, statement: str, _parameters: object, *_rest: object
) -> None:
    """Raise when a guarded engine touches a protected table before its transaction has a scope."""
    protected = _PROTECTED.get(conn.engine.url.database or '')
    # Only engines the app builds (``src.db.engine`` names every session); a test's own engine
    # is how the RLS tests assert the policy itself.
    if protected is None or not conn.engine.url.query.get('application_name'):
        return
    if conn.engine.url.username in protected.bypass_roles:
        return
    if _APPLIES_SCOPE in statement:
        conn.info[_SCOPED_KEY] = True
        return
    match = protected.pattern.search(statement)
    if match is not None and not conn.info.get(_SCOPED_KEY, False):
        msg = (
            f'unscoped read of row-level-secured table {match.group(1)!r} from {_callers()}: '
            'open the session in project_tx or deployment_tx. A read of an empty table '
            f'passes in PostgreSQL and fails in production.\nstatement: {statement[:300]}'
        )
        raise UnscopedReadError(msg)


def install_scope_guard() -> None:
    """Listen on every engine; ``_refuse_unscoped_read`` decides which statements it may refuse.

    Class-level listeners (https://docs.sqlalchemy.org/en/20/core/events.html#sqlalchemy.events.ConnectionEvents)
    also reach the sync engine under each ``AsyncEngine``. Idempotent.
    """
    if not event.contains(Engine, 'before_cursor_execute', _refuse_unscoped_read):
        event.listen(Engine, 'before_cursor_execute', _refuse_unscoped_read)
        event.listen(Engine, 'begin', _mark_transaction_begin)


def remove_scope_guard() -> None:
    """Take the guard off (for the test that shows what it catches)."""
    if event.contains(Engine, 'before_cursor_execute', _refuse_unscoped_read):
        event.remove(Engine, 'before_cursor_execute', _refuse_unscoped_read)
        event.remove(Engine, 'begin', _mark_transaction_begin)


_counter = itertools.count()


SEED_DATABASE_ENV = 'OP_CH2_SEED_DATABASE'
SEED_FIXTURES = frozenset({'planner', 'planned', 'plan_world', 'plan_project', 'plans'})
"""The module fixtures of the gate's files that read the seeded project (they hold the project's id)."""
WIPES_PROJECTS = frozenset({'pg_registry'})
"""Fixtures that empty the project registry at the start of each test: on the seeded database they delete the seed."""


def _reads_seed_safely(fixtures: set[str]) -> bool:
    return bool(SEED_FIXTURES & fixtures) and not WIPES_PROJECTS & fixtures


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        '--seed-warm',
        action='store_true',
        default=False,
        help='build the cached seed of every selected module that declares one and run no test body',
    )


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    """With ``--seed-warm`` a test's fixtures are set up (so its module's seed is built or found) and its
    body is not run."""
    return True if pyfuncitem.config.getoption('seed_warm') else None


def pytest_report_header(config: pytest.Config) -> str | None:
    """Which cache a db run uses, on its first line."""
    from fixtures.db_xdist_grouping import selects_db

    if not selects_db(config.option.markexpr):
        return None
    if seed_cache.cache_off():
        return 'db seed cache: off (the chapter 2 gate variables are set)'
    return seed_cache.choose_cache_server(
        os.environ.get(seed_cache.SERVER_URL_ENV), image_ids=_seed_image_ids
    ).header()


SEED_FIXTURES_BY_ATTRIBUTE = (('pg', 'PG_SEED'), ('pg_module_own', 'PG_MODULE_OWN_SEED'))


def _first_item_per_seed(items: list[pytest.Item]) -> list[pytest.Item]:
    """For ``--seed-warm``: the first test of each module that needs each of its declared seeds."""
    seen: set[tuple[int, str]] = set()
    keep: list[pytest.Item] = []
    for item in items:
        module = getattr(item, 'module', None)
        if module is None:
            continue
        names = set(getattr(item, 'fixturenames', ()))
        for fixture, attribute in SEED_FIXTURES_BY_ATTRIBUTE:
            key = (id(module), attribute)
            if (
                fixture in names
                and getattr(module, attribute, None) is not None
                and key not in seen
            ):
                seen.add(key)
                if item not in keep:
                    keep.append(item)
    return keep


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """With ``--seed-warm``, keep one test for each seed to build. With ``OP_CH2_SEED_DATABASE`` set, run
    only the tests that read the seeded project.

    The other tests of those files build their own data and some delete rows (``DELETE FROM
    item_state``, a project's deletion), which on the gate's one database would destroy the seed, and a
    module that uses ``pg_registry`` (``tests/db/test_ingest_record.py``) empties the registry before each
    test. They run in the wave sweep, on a copy of the template.
    """
    if config.getoption('seed_warm'):
        keep = _first_item_per_seed(items)
        dropped = [i for i in items if i not in keep]
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = keep
        return
    if not os.environ.get(SEED_DATABASE_ENV):
        return
    keep = [i for i in items if _reads_seed_safely(set(getattr(i, 'fixturenames', ())))]
    dropped = [i for i in items if i not in keep]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = keep


def _database_exists(server: PgServer, name: str) -> bool:
    with psycopg.connect(server.conninfo()) as conn:
        return (
            conn.execute('SELECT 1 FROM pg_database WHERE datname = %s', (name,)).fetchone()
            is not None
        )


def _seeded_database(server: PgServer, name: str) -> PgDatabase:
    """The chapter 2 gate's existing database, on the ``OP_TEST_DATABASE_URL`` server.

    The seed (``scripts/validation/ch2_seed_rows.py``) wrote its project into that database; a copy
    of the migrated template would not hold it. The stack's own role passwords are read from the
    ``OP_DB_*_PASSWORD_FILE`` files the gate already runs with, so a test that connects as the
    application role works; the superuser's password is the server URL's.
    """
    if not os.environ.get(URL_ENV):
        msg = f'{SEED_DATABASE_ENV} needs {URL_ENV}: the server that holds the seeded database'
        raise DatabaseUnavailable(msg)
    if not _database_exists(server, name):
        msg = f'{SEED_DATABASE_ENV} names no database on {server.host}:{server.port}: {name}'
        raise DatabaseUnavailable(msg)
    settings = replace(
        DatabaseSettings.from_env(),
        host=server.host,
        direct_host=server.host,
        port=server.port,
        name=name,
        sslmode='prefer',
    )
    passwords = {role: settings.password(role) for role in ('app', 'owner', 'vector')}
    return PgDatabase(server, settings, passwords)


@pytest.fixture(scope='module')
def pg(request: pytest.FixtureRequest, pg_server: PgServer) -> Iterator[PgDatabase]:
    """A fresh copy of the migrated template for one test module.

    With ``OP_CH2_SEED_DATABASE`` set, the existing database of that name instead: no copy, and
    no drop at the end (the gate's plan tests read the seeded project as it is).
    """
    seeded = os.environ.get(SEED_DATABASE_ENV)
    if seeded:
        database = _seeded_database(pg_server, seeded)
        _PROTECTED[seeded] = _read_protected(database.conninfo('super'))
        install_scope_guard()
        try:
            yield database
        finally:
            _PROTECTED.pop(seeded, None)
        return
    yield from _database_copy(request, _declared_seed(request, 'PG_SEED'))


@pytest.fixture
def pg_own(request: pytest.FixtureRequest) -> Iterator[PgDatabase]:
    """A fresh copy of the migrated template for ONE test.

    For a test that changes what is in the database at a level other tests of its module must not see
    (it creates tables with fixed names, restores a dump over the database): the module's ``pg`` is
    shared by every test of the file, so a second such test finds the first one's objects. It is
    the template's own copy (never the gate's seeded database).
    """
    yield from _database_copy(request)


@pytest.fixture
def pg_empty(request: pytest.FixtureRequest) -> Iterator[PgDatabase]:
    """An empty database for ONE test, on the template's server and with its role passwords.

    Not migrated: a test that must start from another revision than the head (an install of a released
    version) upgrades it itself with ``migrate.upgrade(..., revision=...)``.
    """
    server, _template, secrets = request.getfixturevalue('_pg_template')
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    name = f'op_e_{_RUN_ID}_{worker}_{next(_counter)}'
    _run_as_super(server, sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
    try:
        yield PgDatabase(server, _settings_for(server, name, secrets))
    finally:
        _run_as_super(
            server,
            sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(sql.Identifier(name)),
        )


@pytest.fixture(scope='module')
def pg_module_own(request: pytest.FixtureRequest) -> Iterator[PgDatabase]:
    """A fresh copy of the migrated template for ONE module, never the gate's seeded database.

    For a frame that writes rows with keys it picks itself (``base + g``): the module's ``pg`` is shared with
    the fixtures that draw keys from the identity sequences, and whichever the worker builds second collides
    with the first (``pk_photo_state``), so the order xdist hands a worker its tests decides the run.

    A module that declares ``PG_MODULE_OWN_SEED`` gets a copy of that seed instead."""
    yield from _database_copy(request, _declared_seed(request, 'PG_MODULE_OWN_SEED'))


GATE_PROJECT_ENV = 'OP_CH2_SEED_PROJECT'


def _declared_seed(request: pytest.FixtureRequest, attribute: str) -> seed_cache.Seed | None:
    """The module's declared seed, unless the chapter 2 gate's variables are set: the gate reads its own
    database and project, so the cache is not used at all."""
    if seed_cache.cache_off():
        return None
    return seed_cache.declared_seed(request.module, attribute)


@dataclass(frozen=True)
class _SeedHost:
    cache: seed_cache.SeedCache
    server: PgServer
    """The server the cached seeds and their copies live on: the seed server, or this run's own."""


def _seed_image_ids() -> tuple[str, str]:
    return seed_cache.docker_image_ids(seed_cache.SEED_CONTAINER, POSTGRES_IMAGE)


def _server_image_id(server: PgServer) -> str:
    """The image a run's own server runs; a server named by ``OP_TEST_DATABASE_URL`` has none we can read."""
    container = server.container
    if container is None:
        return 'external'
    return str(container.get_wrapped_container().image.id)


def build_seed_host(
    server: PgServer,
    template: str,
    secrets: Path,
    choice: seed_cache.CacheChoice,
    *,
    run_id: str = _RUN_ID,
    worker: str = 'main',
) -> _SeedHost:
    """The seed cache of a process: on the seed server when ``choice`` names one, else on ``server``, this
    process's own, where the migrated ``template`` is the base."""
    cache_server = _server_from_url(choice.url) if choice.url else server

    def template_parts() -> dict[str, str]:
        with psycopg.connect(server.conninfo(template), autocommit=True) as conn:
            return seed_cache.fingerprint_parts(conn)

    def build_base(name: str) -> None:
        if choice.url is None:  # the run's own template is a migrated base already
            seed_policy.retry_in_use(
                lambda: _run_as_super(
                    server,
                    sql.SQL('CREATE DATABASE {} TEMPLATE {}').format(
                        sql.Identifier(name), sql.Identifier(template)
                    ),
                )
            )
            return
        _run_as_super(cache_server, sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        migrate.upgrade(
            _settings_for(cache_server, name, secrets), super_user=cache_server.super_user
        )

    setup = seed_cache.CacheSetup(
        conninfo=cache_server.conninfo,
        build_base=build_base,
        template_parts=template_parts,
        image_id=choice.image_id or _server_image_id(server),
        server_command=SERVER_COMMAND,
        run_id=run_id,
        worker=worker,
        strategy=seed_cache.PERSISTENT_COPY_STRATEGY if choice.url else seed_cache.COPY_STRATEGY,
        cap_gb=seed_cache.DEFAULT_CACHE_GB if choice.url else seed_cache.OWN_SERVER_CACHE_GB,
    )
    return _SeedHost(seed_cache.SeedCache(setup), cache_server)


@pytest.fixture(scope='session')
def _seed_host(_pg_template: tuple[PgServer, str, Path]) -> _SeedHost:
    """Where this process's seeded modules cache: the seed server when ``OP_TEST_SEED_SERVER_URL`` names a
    running one on the current image, else this process's own server for the run (the same code path)."""
    server, template, secrets = _pg_template
    choice = seed_cache.choose_cache_server(
        os.environ.get(seed_cache.SERVER_URL_ENV), image_ids=_seed_image_ids
    )
    if choice.url is None and os.environ.get(seed_cache.SERVER_URL_ENV):
        # the header is the controller's answer; a worker that differs builds every seed for itself
        warnings.warn(
            f'the seed server is not used by this process: {choice.reason}',
            SeedServerRefusedWarning,
            stacklevel=2,
        )
    return build_seed_host(
        server,
        template,
        secrets,
        choice,
        worker=os.environ.get('PYTEST_XDIST_WORKER', 'main'),
    )


def _database_size(server: PgServer, name: str) -> int:
    with psycopg.connect(server.conninfo()) as conn:
        row = conn.execute('SELECT pg_database_size(%s)', (name,)).fetchone()
    return int(row[0]) if row else 0


def _database_copy(
    request: pytest.FixtureRequest, seed: seed_cache.Seed | None = None
) -> Iterator[PgDatabase]:
    server, template, secrets = request.getfixturevalue('_pg_template')
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    handle: Mapping[str, Any] = {}
    timing: seed_cache.CopyTiming | None = None
    if seed is None:
        name = f'op_t_{_RUN_ID}_{worker}_{next(_counter)}'
        # the run's template was read for its fingerprint: its backend may not have exited yet
        seed_policy.retry_in_use(
            lambda: _run_as_super(
                server,
                sql.SQL('CREATE DATABASE {} TEMPLATE {}').format(
                    sql.Identifier(name), sql.Identifier(template)
                ),
            )
        )
    else:
        host: _SeedHost = request.getfixturevalue('_seed_host')
        server = host.server
        name = seed_policy.copy_name(_RUN_ID, worker, next(_counter))
        with seed_setup_budget():
            copied = host.cache.copy_into(seed, name)
        handle, timing = copied.handle, copied.timing
    database = PgDatabase(
        server, _settings_for(server, name, secrets), seed=MappingProxyType(dict(handle))
    )
    _PROTECTED[name] = _read_protected(database.conninfo('super'))
    install_scope_guard()
    try:
        yield database
    finally:
        _PROTECTED.pop(name, None)
        if log := os.environ.get(db_xdist_grouping.SIZE_LOG_ENV):
            seed_cache.append_size_line(
                log, request.module.__name__, name, _database_size(server, name), timing
            )
        _run_as_super(
            server,
            sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(sql.Identifier(name)),
        )


@pytest.fixture
def two_sessions(pg: PgDatabase) -> Iterator[tuple[Session, Session]]:
    """Two sessions on two connections of the application role, for race tests."""
    engine = pg.engine('app')
    first, second = Session(engine), Session(engine)
    try:
        yield first, second
    finally:
        first.close()
        second.close()
        engine.dispose()


@pytest.fixture
def pg_env(pg: PgDatabase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[PgDatabase]:
    """Point this process's settings at ``pg`` and drop the engines a test built (:func:`point_settings_at`)."""
    yield from point_settings_at(pg, monkeypatch, tmp_path)


def point_settings_at(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[PgDatabase]:
    """Point this process's settings at ``pg`` and drop the engines a test built.

    A module that reads a module-own database (``pg_module_own``) and also calls a service redefines ``pg_env``
    over this, so ``bound_async_engine`` reaches the database its plan statements read.

    It sets no ``WEB_CONCURRENCY``: only the API has one, so a test that exercises the API engine
    sets it itself and a test that calls a service binds ``bound_async_engine``.

    The store is a folder under ``tmp_path`` unless the test set ``OP_STORAGE_URL`` first (``export_store``,
    ``fake_bucket``). No ``api-py`` or ``jobs`` worker starts without one (``require_front_settings``), and
    a service the test calls may write or delete under it: a photo erase deletes the photo's burned copies
    under ``exports/outbound/`` (``src/services/erasure/files.py``).
    """
    from src.config.storage import STORAGE_URL_VAR
    from src.db import engine as db_engine

    for name, value in pg.environ().items():
        monkeypatch.setenv(name, value)
    if STORAGE_URL_VAR not in os.environ:
        monkeypatch.setenv(STORAGE_URL_VAR, f'file://{tmp_path / "op_store"}')
    yield pg
    for engine in list(db_engine._engines.values()):  # test-only cache reset
        (engine.sync_engine if hasattr(engine, 'sync_engine') else engine).dispose()
    db_engine._engines.clear()


# ``DISCARD ALL`` without its ``DISCARD PLANS`` and ``DEALLOCATE ALL`` (the list is on the page of the command,
# https://www.postgresql.org/docs/18/sql-discard.html): the session's state goes, the planned statements stay,
# as they do in the product's own pool.
SESSION_RESET = (
    'CLOSE ALL; SET SESSION AUTHORIZATION DEFAULT; RESET ALL; UNLISTEN *; '
    'SELECT pg_advisory_unlock_all(); DISCARD TEMP; DISCARD SEQUENCES'
)


def reused_async_engine(application_name: str) -> AsyncEngine:
    """The test double of ``new_task_async_engine``: the same settings, but a returned connection is reused.

    A new connection for each of a test's transactions (``NullPool``) is a new server process and an empty
    catalogue cache each time, which was most of the work of a test that calls a service a thousand times.
    A connection goes back as new: rolled back, then :data:`SESSION_RESET` (settings, temporary tables, advisory
    locks, LISTEN), sent from the pool's ``reset`` event as SQLAlchemy documents it
    (https://docs.sqlalchemy.org/en/21/core/pooling.html, "Reset On Return").

    The connections outlive an event loop: a test calls ``asyncio.run`` many times. psycopg asks for the running
    loop at each wait and keeps none, and the pool has no overflow limit, so nothing waits on its queue (the
    one place it would hold a loop). The caller disposes the engine before its database is dropped."""
    from src.db import engine as db_engine

    settings = DatabaseSettings.from_env()
    engine = create_async_engine(
        db_engine.database_url(settings, application_name=application_name),
        connect_args=db_engine._connect_args(settings, job_limits=True),
        hide_parameters=db_engine.HIDE_PARAMETERS,
        pool_size=4,
        max_overflow=-1,
        pool_pre_ping=True,
        pool_reset_on_return=None,
        pool_use_lifo=True,
    )

    @event.listens_for(engine.sync_engine, 'reset')
    def as_new(dbapi_connection: Any, _record: Any, state: PoolResetState) -> None:
        if state.terminate_only:
            return
        dbapi_connection.rollback()
        dbapi_connection.autocommit = True  # DISCARD TEMP cannot run in a transaction
        dbapi_connection.run_async(lambda conn: conn.execute(SESSION_RESET, prepare=False))
        dbapi_connection.autocommit = False

    return engine


@pytest.fixture
def bound_async_engine(pg_env: PgDatabase) -> Iterator[AsyncEngine]:
    """The engine a worker's entry point binds, for a test that calls a service directly
    (:func:`reused_async_engine`)."""
    from src.db import engine as db_engine

    engine = reused_async_engine('op-test')
    with db_engine.bind_async_engine(engine):
        yield engine
    asyncio.run(engine.dispose())


@pytest.fixture
def api_async_engine(pg_env: PgDatabase, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A test double for the API's request-path engine, for tests that drive the app.

    ``TestClient`` and ``ASGITransport`` run the app on a portal thread or loop that does not
    inherit the test's bound engine, so the app reaches ``get_async_engine``. The double needs no
    ``WEB_CONCURRENCY`` and works over the test's several event loops (:func:`reused_async_engine`). A test of
    the real API pool sets ``WEB_CONCURRENCY`` and uses ``get_async_engine`` itself.
    """
    from src.db import engine as db_engine

    engine = reused_async_engine('op-test-api')
    monkeypatch.setattr(db_engine, 'get_async_engine', lambda: engine)
    yield
    asyncio.run(engine.dispose())


@pytest.fixture
def api_worker_env(pg_env: PgDatabase, monkeypatch: pytest.MonkeyPatch) -> PgDatabase:
    """The environment of an API worker (``WEB_CONCURRENCY``), for a test of the real API engine."""
    monkeypatch.setenv('WEB_CONCURRENCY', '4')
    return pg_env
