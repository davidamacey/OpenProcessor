"""Lazy, per-process database engines.

Nothing here runs at import: an engine is built on first use and keyed by ``os.getpid()``, so a
process forked after an engine exists (a Celery pool child) builds its own instead of sharing
the parent's sockets. ``dispose_inherited_engines`` drops the parent's pools in the child
without closing the parent's connections, as the SQLAlchemy pooling documentation recommends.

Which engine to use: inside a Celery child, everything on the task's event loop uses a
per-task ``NullPool`` async engine (built in the loop, disposed before it ends); everything on
a thread or outside the loop (claim, heartbeat, terminal write) uses the child's sync engine.
In the API process request code uses the async engine, and the 1 s and 5 s polls use their own
one-connection sync engine so they never queue behind requests. An async session is never
handed to a thread and a sync connection is never used from the loop.

``async_session_factory`` is how services reach the async engine, and it follows
``current_async_engine``: the engine bound to the running context by ``bind_async_engine``,
else the API engine. A process that is not the API (the job runtime, a worker, a script, the
migrate step) binds its own engine before it starts any task: ``run_with_engine`` for a
worker, a script or a one-shot step. Python copies the current context
into every task it creates (https://docs.python.org/3/library/contextvars.html), so a binding
made around a handler or an entry coroutine reaches everything that coroutine awaits or spawns.
"""

from __future__ import annotations

import contextvars
import os
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import psycopg
import psycopg.conninfo
from sqlalchemy import create_engine, pool
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import create_async_engine

from src.config.api_pools import db_pool_size
from src.config.database import CONNECT_TIMEOUT_S, DatabaseSettings
from src.db.pool_metrics import time_checkouts


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from sqlalchemy.engine import Connection, Engine
    from sqlalchemy.ext.asyncio import AsyncEngine

DRIVER = 'postgresql+psycopg'
# How long a request waits for a pooled connection before it is told 503 ``database_busy``. Short on
# purpose: a request can wait for a connection three times (the project registry's and the config
# store's refresh on the poll pool, then its own session) and then for a lock up to the app role's
# ``lock_timeout`` (``src/db/roles.py``), and the waits add up. With 1 s and 2 s a request that
# can get neither is answered within 5 s even then; with 5 s and 5 s it took 15 s (gate 6.3: a
# held ACCESS EXCLUSIVE lock, 200 concurrent requests). SQLAlchemy's default is 30 s, meant for
# batch programs: https://docs.sqlalchemy.org/en/21/core/pooling.html#sqlalchemy.pool.QueuePool
POOL_TIMEOUT_S = 1
POOL_RECYCLE_S = 1800
# A job worker runs batched backfills and bulk inserts that the API role's short limits would cancel.
JOB_STATEMENT_TIMEOUT = '30min'
JOB_LOCK_TIMEOUT = '30s'
CHILD_POOL_SIZE = 2
# A Celery child's claim, heartbeat thread and terminal write share its two connections: a heartbeat
# that gave up on a busy pool would lose the job's lease, so it keeps the 5 s wait it always had
# and not the short request wait (``POOL_TIMEOUT_S``).
CHILD_POOL_TIMEOUT_S = 5
# A worker that shares its two connections among concurrent coroutines waits longer than a request.
WORKER_POOL_TIMEOUT_S = 30
# A periodic tick holds one connection for its advisory-lock transaction and opens its body's
# sessions inside it; the deepest body nests a session and a job start (two sessions), so three
# connections are in use at once. One spare; a mistake that needs more fails after
# TICK_POOL_TIMEOUT_S with a pool timeout instead of hanging the tick.
TICK_POOL_SIZE = 4
TICK_POOL_TIMEOUT_S = 5
VECTOR_POOL_SIZE = 2  # one DDL connection and one that samples what blocks it (``lock_retry``)

_lock = threading.Lock()
_engines: dict[tuple[str, int], Any] = {}
_bound_async_engine: contextvars.ContextVar[AsyncEngine | None] = contextvars.ContextVar(
    'op_db_async_engine', default=None
)


def database_url(
    settings: DatabaseSettings,
    role: str = 'app',
    *,
    direct: bool = False,
    application_name: str | None = None,
) -> URL:
    query = {'sslmode': settings.sslmode}
    if application_name:
        query['application_name'] = application_name
    return URL.create(
        DRIVER,
        username=settings.user(role),
        password=settings.password(role),
        host=settings.direct_host if direct else settings.host,
        port=settings.port,
        database=settings.name,
        query=query,
    )


def _connect_args(settings: DatabaseSettings, *, job_limits: bool) -> dict[str, Any]:
    args: dict[str, Any] = {'connect_timeout': CONNECT_TIMEOUT_S}
    if settings.pooler == 'pgbouncer':
        # Server-side prepared statements do not survive a transaction pooler.
        args['prepare_threshold'] = None
    elif job_limits:
        args['options'] = (
            f'-c statement_timeout={JOB_STATEMENT_TIMEOUT} -c lock_timeout={JOB_LOCK_TIMEOUT}'
        )
    return args


HIDE_PARAMETERS = True
"""Every engine hides statement parameters: ``create_engine(hide_parameters=True)`` keeps them out of
INFO logging and out of the text of a ``StatementError`` (SQLAlchemy 2.1 ``create_engine``), so a bound
value (a reading of plate text) never lands in a log line or a job's error message."""


def _pool_options(size: int, *, timeout: int | None = POOL_TIMEOUT_S) -> dict[str, Any]:
    return {
        'hide_parameters': HIDE_PARAMETERS,
        'pool_size': size,
        'max_overflow': 0,
        'pool_timeout': timeout,
        'pool_pre_ping': True,
        'pool_recycle': POOL_RECYCLE_S,
        'pool_use_lifo': True,
    }


def _cached[T](kind: str, build: Callable[[], T]) -> T:
    key = (kind, os.getpid())
    with _lock:
        if key not in _engines:
            _engines[key] = build()
        engine: T = _engines[key]
        return engine


def get_async_engine() -> AsyncEngine:
    """The API request-path engine: ``max_overflow=0`` and a short wait that the app maps to 503."""

    def build() -> AsyncEngine:
        settings = DatabaseSettings.from_env()
        engine = create_async_engine(
            database_url(settings, application_name=f'op-api-{os.getpid()}'),
            connect_args=_connect_args(settings, job_limits=False),
            **_pool_options(db_pool_size(settings)),
        )
        time_checkouts(engine.sync_engine.pool)
        return engine

    return _cached('async', build)


@contextmanager
def bind_async_engine(engine: AsyncEngine) -> Iterator[AsyncEngine]:
    """Make ``engine`` the one ``async_session_factory`` uses inside this block.

    The caller owns the engine and disposes it. The binding is a context variable, so it is
    seen by this coroutine and by every task created while it is set.
    """
    token = _bound_async_engine.set(engine)
    try:
        yield engine
    finally:
        _bound_async_engine.reset(token)


def current_async_engine() -> AsyncEngine:
    """The bound engine, else the API request-path engine (which fails closed off the API)."""
    bound = _bound_async_engine.get()
    return bound if bound is not None else get_async_engine()


def get_poll_engine() -> Engine:
    """One connection for the API's registry and config polls, apart from the request pool."""

    def build() -> Engine:
        settings = DatabaseSettings.from_env()
        return create_engine(
            database_url(settings, application_name=f'op-poll-{os.getpid()}'),
            connect_args=_connect_args(settings, job_limits=False),
            **_pool_options(1),
        )

    return _cached('poll', build)


def get_sync_engine(application_name: str | None = None) -> Engine:
    """A Celery child's sync engine (claim, heartbeat thread, terminal write): two connections."""

    def build() -> Engine:
        settings = DatabaseSettings.from_env()
        return create_engine(
            database_url(settings, application_name=application_name or f'op-job-{os.getpid()}'),
            connect_args=_connect_args(settings, job_limits=True),
            **_pool_options(CHILD_POOL_SIZE, timeout=CHILD_POOL_TIMEOUT_S),
        )

    return _cached('sync', build)


def new_task_async_engine(application_name: str | None = None) -> AsyncEngine:
    """A fresh ``NullPool`` async engine for one task's event loop. The caller disposes it."""
    settings = DatabaseSettings.from_env()
    return create_async_engine(
        database_url(settings, application_name=application_name or f'op-job-{os.getpid()}'),
        connect_args=_connect_args(settings, job_limits=True),
        hide_parameters=HIDE_PARAMETERS,
        poolclass=pool.NullPool,
        pool_pre_ping=True,
    )


def new_worker_async_engine(application_name: str) -> AsyncEngine:
    """A small bounded async pool for a long-running worker or script (``pool_size=2``).

    The caller binds it with ``bind_async_engine`` and disposes it; ``run_with_engine`` does both.
    """
    settings = DatabaseSettings.from_env()
    return create_async_engine(
        database_url(settings, application_name=f'{application_name}-{os.getpid()}'),
        connect_args=_connect_args(settings, job_limits=True),
        **_pool_options(CHILD_POOL_SIZE, timeout=WORKER_POOL_TIMEOUT_S),
    )


def new_tick_async_engine(application_name: str) -> AsyncEngine:
    """A bounded pooled async engine for ONE periodic tick, on that tick's event loop.

    Connections are reused across the tick's projects and statements instead of one new session
    (fork plus password handshake) per checkout. It must be disposed before its loop ends; see
    :func:`run_with_tick_engine`. https://docs.sqlalchemy.org/en/21/orm/extensions/asyncio.html
    """
    settings = DatabaseSettings.from_env()
    return create_async_engine(
        database_url(settings, application_name=f'{application_name}-{os.getpid()}'),
        connect_args=_connect_args(settings, job_limits=True),
        **_pool_options(TICK_POOL_SIZE, timeout=TICK_POOL_TIMEOUT_S),
    )


def new_vector_async_engine(application_name: str) -> AsyncEngine:
    """The ``op_vector`` role's small autocommit pool for one event loop (15a section 6.1); the
    caller disposes it. Only ``src/services/embedding_spaces/ddl.py`` uses it.

    Straight to the database host: DDL never meets a transaction pooler. Autocommit, because
    ``CREATE INDEX CONCURRENTLY`` cannot run in a transaction block; a caller that needs one
    transaction takes ``engine.execution_options(isolation_level=...)``, which shares this pool
    (https://docs.sqlalchemy.org/en/21/core/connections.html, "Setting Transaction Isolation Levels
    including DBAPI Autocommit"). The role's own timeouts apply at login, so none are set here.
    """
    settings = DatabaseSettings.from_env()
    return create_async_engine(
        database_url(
            settings,
            'vector',
            direct=True,
            application_name=f'{application_name}-{os.getpid()}',
        ),
        connect_args={'connect_timeout': CONNECT_TIMEOUT_S},
        isolation_level='AUTOCOMMIT',
        **_pool_options(VECTOR_POOL_SIZE, timeout=WORKER_POOL_TIMEOUT_S),
    )


async def run_with_tick_engine[T](awaitable: Awaitable[T], application_name: str) -> T:
    """Await a tick's body with its own pooled engine bound; dispose it on every exit path."""
    engine = new_tick_async_engine(application_name)
    try:
        with bind_async_engine(engine):
            return await awaitable
    finally:
        await engine.dispose()


async def run_with_engine[T](
    awaitable: Awaitable[T], application_name: str, *, one_shot: bool = False
) -> T:
    """Await ``awaitable`` with its own engine bound, then dispose the engine.

    The entry point of every process that is not the API wraps its coroutine in this:
    ``asyncio.run(run_with_engine(main(), 'op-name'))``. The binding is made inside the loop's
    root task, so every task the coroutine creates inherits it. ``one_shot`` (migrate, verify)
    uses a ``NullPool`` engine that holds no idle connection; otherwise a pool of two.
    """
    engine = (
        new_task_async_engine(application_name)
        if one_shot
        else new_worker_async_engine(application_name)
    )
    try:
        with bind_async_engine(engine):
            return await awaitable
    finally:
        await engine.dispose()


def _unpooled_engine(
    settings: DatabaseSettings,
    role: str,
    application_name: str,
    *,
    direct: bool,
    database: str | None = None,
    isolation_level: str | None = None,
) -> Engine:
    """A ``NullPool`` engine: every connection is opened on checkout and closed on release.

    ``NullPool`` is SQLAlchemy's pool that keeps no connection
    (https://docs.sqlalchemy.org/en/21/core/pooling.html#sqlalchemy.pool.NullPool). ``isolation_level``
    is the engine-wide setting of ``create_engine`` (``'AUTOCOMMIT'`` for DDL that cannot run in a
    transaction block).
    """
    url = database_url(settings, role, direct=direct, application_name=application_name)
    options: dict[str, Any] = (
        {} if isolation_level is None else {'isolation_level': isolation_level}
    )
    return create_engine(
        url if database is None else url.set(database=database),
        connect_args={'connect_timeout': CONNECT_TIMEOUT_S},
        hide_parameters=HIDE_PARAMETERS,
        poolclass=pool.NullPool,
        **options,
    )


@contextmanager
def one_off_connection(
    role: str = 'app',
    application_name: str | None = None,
    *,
    direct: bool = True,
    database: str | None = None,
    settings: DatabaseSettings | None = None,
    isolation_level: str | None = None,
) -> Iterator[Connection]:
    """One unpooled connection, straight to the database host unless ``direct`` is false.

    For startup checks and for a revision that changes the vector tables as their owner. Closing it
    ends the session. ``database`` replaces the live database (``OP_DB_NAME``), for a look at the
    cluster through ``postgres``; ``settings`` replaces the environment's (the migration runner is
    pointed at another server through its settings).
    """
    engine = _unpooled_engine(
        settings or DatabaseSettings.from_env(),
        role,
        application_name or f'op-{os.getpid()}',
        direct=direct,
        database=database,
        isolation_level=isolation_level,
    )
    try:
        with engine.connect() as connection:
            yield connection
    finally:
        engine.dispose()


def server_engine(
    settings: DatabaseSettings, database: str, application_name: str, *, autocommit: bool = False
) -> Engine:
    """An unpooled engine as the superuser on ``database`` of the direct host, never through a pooler.

    For a dump's restore, the count of what came back and the swap of the live database
    (``src/services/backup``); ``settings`` names the server, which is not always the live one.
    The caller disposes it.
    """
    return _unpooled_engine(
        settings,
        'super',
        application_name,
        direct=True,
        database=database,
        isolation_level='AUTOCOMMIT' if autocommit else None,
    )


# libpq: probe an idle connection after 10 s, every 5 s, drop after 3 misses; fail a send that is
# unacknowledged for 30 s, so a half-open connection fails in about 30 s instead of after the
# kernel's retransmission time
# (https://www.postgresql.org/docs/current/libpq-connect.html#LIBPQ-PARAMKEYWORDS).
_KEEPALIVES = {
    'keepalives': '1',
    'keepalives_idle': '10',
    'keepalives_interval': '5',
    'keepalives_count': '3',
    'tcp_user_timeout': '30000',
}


def direct_conninfo(
    settings: DatabaseSettings,
    role: str,
    database: str,
    application_name: str,
    *,
    keepalives: bool = False,
) -> str:
    """A libpq connection string to ``database`` on the direct host as ``role``.

    Built with ``psycopg.conninfo.make_conninfo``, which quotes every value
    (https://www.psycopg.org/psycopg3/docs/api/connections.html#psycopg.conninfo.make_conninfo).
    ``keepalives`` adds the TCP keepalive and user-timeout parameters for a connection that is held
    for a long time.
    """
    return psycopg.conninfo.make_conninfo(
        host=settings.direct_host,
        port=settings.port,
        dbname=database,
        user=settings.user(role),
        password=settings.password(role),
        sslmode=settings.sslmode,
        application_name=application_name,
        connect_timeout=CONNECT_TIMEOUT_S,
        **(_KEEPALIVES if keepalives else {}),
    )


def connect_autocommit(conninfo: str) -> psycopg.Connection[Any]:
    """A psycopg connection in autocommit mode: for ``CREATE DATABASE``, which cannot run in a
    transaction block, and for a session advisory lock that is held for a process's life. The caller
    closes it."""
    return psycopg.connect(conninfo, autocommit=True)


def server_connection(
    settings: DatabaseSettings, database: str, application_name: str
) -> psycopg.Connection[Any]:
    """An autocommit connection as the superuser on ``database`` of the direct host (see
    :func:`server_engine`); the caller closes it."""
    return connect_autocommit(direct_conninfo(settings, 'super', database, application_name))


def dispose_inherited_engines() -> None:
    """In a forked child: forget every engine built by the parent without closing its sockets."""
    with _lock:
        for (kind, pid), engine in list(_engines.items()):
            if pid == os.getpid():
                continue
            sync_engine = engine.sync_engine if kind == 'async' else engine
            sync_engine.dispose(close=False)
            del _engines[(kind, pid)]


async def dispose_engines() -> None:
    """Close this process's pools (API shutdown)."""
    with _lock:
        mine = [(k, e) for (k, pid), e in _engines.items() if pid == os.getpid()]
        for kind, _ in mine:
            del _engines[(kind, os.getpid())]
    for kind, engine in mine:
        if kind == 'async':
            await engine.dispose()
        else:
            engine.dispose()


__all__ = [
    'bind_async_engine',
    'connect_autocommit',
    'current_async_engine',
    'direct_conninfo',
    'dispose_engines',
    'dispose_inherited_engines',
    'get_async_engine',
    'get_poll_engine',
    'get_sync_engine',
    'new_task_async_engine',
    'new_vector_async_engine',
    'new_worker_async_engine',
    'one_off_connection',
    'run_with_engine',
    'run_with_tick_engine',
    'server_connection',
    'server_engine',
]
