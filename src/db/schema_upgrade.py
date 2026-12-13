"""The schema upgrade itself: roles, the migrate lock and ``alembic upgrade head``.

Lives in ``src`` so the backup restore (``services/backup/dump_restore.py``) and the one-shot
``scripts/db/migrate.py`` runner share one copy; product code must not import ``scripts``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, pool, text
from sqlalchemy.engine import URL

from src.config.advisory_locks import MIGRATE
from src.config.database import (
    CONNECT_TIMEOUT_S,
    MAINTENANCE_DATABASE,
    SUPER_USER,
    DatabaseSettings,
)
from src.db import roles


if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

REPO_ROOT = Path(__file__).resolve().parents[2]
MIGRATE_LOCK = (MIGRATE, 0)
# Roles are cluster-wide, so two runners must not write them at the same moment.
ROLES_LOCK = (MIGRATE, 1)
LOCK_POLL_S = 0.5
LOCK_WAIT_S = 3600


def alembic_config() -> Config:
    return Config(str(REPO_ROOT / 'alembic.ini'))


def _conninfo(
    settings: DatabaseSettings, user: str, password: str, dbname: str | None = None
) -> str:
    return psycopg.conninfo.make_conninfo(
        host=settings.direct_host,
        port=settings.port,
        dbname=dbname or settings.name,
        user=user,
        password=password,
        sslmode=settings.sslmode,
        application_name='op-migrate',
        connect_timeout=CONNECT_TIMEOUT_S,
    )


def owner_connection(settings: DatabaseSettings) -> Connection:
    url = URL.create(
        'postgresql+psycopg',
        username=settings.owner_user,
        password=settings.password('owner'),
        host=settings.direct_host,
        port=settings.port,
        database=settings.name,
        query={'sslmode': settings.sslmode, 'application_name': 'op-migrate'},
    )
    return create_engine(
        url,
        connect_args={'connect_timeout': CONNECT_TIMEOUT_S},
        hide_parameters=True,
        poolclass=pool.NullPool,
    ).connect()


def _take_migrate_lock(conn: Connection) -> None:
    """Take the migrate lock by polling ``pg_try_advisory_lock``, one short transaction per try.

    A blocking ``pg_advisory_lock`` keeps its waiter's snapshot open for the whole wait, and the
    holder's ``CREATE INDEX CONCURRENTLY`` (a revision with an autocommit block) waits for every
    older snapshot to end: the two wait for each other and PostgreSQL aborts one with a deadlock
    (CREATE INDEX, "Building Indexes Concurrently"). Polling holds no snapshot between tries.

    Raises:
        TimeoutError: another runner held the lock for ``LOCK_WAIT_S``.
    """
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        got = conn.execute(
            text('SELECT pg_try_advisory_lock(:a, :b)'),
            {'a': MIGRATE_LOCK[0], 'b': MIGRATE_LOCK[1]},
        ).scalar_one()
        conn.commit()
        if got:
            return
        if time.monotonic() >= deadline:
            msg = f'another migration runner held the migrate lock for {LOCK_WAIT_S} s'
            raise TimeoutError(msg)
        time.sleep(LOCK_POLL_S)


def upgrade(
    settings: DatabaseSettings, *, super_user: str = SUPER_USER, revision: str = 'head'
) -> None:
    """Bring the database to ``revision``: the head, or a release's head where a test starts an upgrade."""
    super_password = settings.password('super')
    # Roles belong to the cluster, and an advisory lock belongs to one database, so they are
    # created from the maintenance database every cluster has. The ``ALTER SCHEMA`` / ``GRANT`` of
    # ``prepare_database`` update catalog rows that two concurrent runners also share (PostgreSQL
    # answers "tuple concurrently updated"), so they run under the same lock.
    with psycopg.connect(
        _conninfo(settings, super_user, super_password, MAINTENANCE_DATABASE), autocommit=True
    ) as bootstrap:
        bootstrap.execute('SELECT pg_advisory_lock(%s, %s)', ROLES_LOCK)
        try:
            roles.ensure_roles(bootstrap, settings)
            with psycopg.connect(
                _conninfo(settings, super_user, super_password), autocommit=True
            ) as target:
                roles.prepare_database(target, settings)
        finally:
            bootstrap.execute('SELECT pg_advisory_unlock(%s, %s)', ROLES_LOCK)

    with owner_connection(settings) as conn:
        _take_migrate_lock(conn)
        try:
            cfg = alembic_config()
            cfg.attributes['connection'] = conn
            # a revision that must act as another role (0054 indexes the vec tables as op_vector)
            cfg.attributes['settings'] = settings
            command.upgrade(cfg, revision)
            conn.commit()
            # The grants name the head's objects (txt.lookalike_key comes with 0081), so a database left at an
            # older revision gets them when it reaches the head.
            if revision == 'head':
                with psycopg.connect(
                    _conninfo(settings, settings.owner_user, settings.password('owner')),
                    autocommit=True,
                ) as grants:
                    roles.apply_grants(grants, settings)
        finally:
            conn.rollback()
            conn.execute(
                text('SELECT pg_advisory_unlock(:a, :b)'),
                {'a': MIGRATE_LOCK[0], 'b': MIGRATE_LOCK[1]},
            )
            conn.commit()
