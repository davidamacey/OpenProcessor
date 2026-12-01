#!/usr/bin/env python3
"""The one place that changes the schema: ``upgrade``, ``current`` and ``check``.

``upgrade`` is what the one-shot ``db-migrate`` service runs. As the bootstrap superuser it
creates the owner, application and vector roles and what only a superuser may create (the
extensions and the ``vec`` schema, ``src/db/roles.py``); then, as the owner on the direct host (never through
a pooler: the lock below is a session lock), it takes the advisory lock ``(2, 0)`` for the whole
run (polling ``pg_try_advisory_lock``, see ``_take_migrate_lock``), upgrades to head on that same
connection, re-applies the application role's grants and unlocks. Two runners started together serialize and the second finds the schema at head.

After the schema is at head the same step syncs the embedding model catalog, seeds the shipped
models' engine rows, creates the
``default`` project of a fresh install and the built-in ``core`` library with its vector tables
(this is the only service that holds the ``op_vector`` secret besides ``jobs-worker``; the API holds
``op_app`` only and just checks ``core``).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, pool, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from src.config.advisory_locks import MIGRATE
from src.config.database import CONNECT_TIMEOUT_S, SUPER_USER, DatabaseSettings
from src.db import roles
from src.db.engine import one_off_connection, run_with_engine
from src.db.session import sync_deployment_tx
from src.services.core_library import ensure_core_library
from src.services.embedding_spaces.catalog import sync_catalog
from src.services.projects.bootstrap import bootstrap_default_project
from src.services.projects.script_binding import bind_script_actor
from src.services.training.builtin_engines import seed_builtin_engines


if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

REPO_ROOT = Path(__file__).resolve().parents[2]
MIGRATE_LOCK = (MIGRATE, 0)
# Roles are cluster-wide, so two runners must not write them at the same moment.
ROLES_LOCK = (MIGRATE, 1)
MAINTENANCE_DATABASE = 'postgres'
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


def _owner_connection(settings: DatabaseSettings) -> Connection:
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


def upgrade(settings: DatabaseSettings, *, super_user: str = SUPER_USER) -> None:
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

    with _owner_connection(settings) as conn:
        _take_migrate_lock(conn)
        try:
            cfg = alembic_config()
            cfg.attributes['connection'] = conn
            command.upgrade(cfg, 'head')
            conn.commit()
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


def sync_embedding_catalog() -> None:
    """Insert the catalog rows a project create needs (it fails closed without them)."""
    with (
        one_off_connection('app', application_name='op-migrate-catalog') as conn,
        Session(bind=conn) as session,
    ):
        sync_catalog(session)


def seed_builtin_models() -> None:
    """Insert the engine rows (with their contracts) of the models the repository ships."""
    with (
        one_off_connection('app', application_name='op-migrate-engines') as conn,
        Session(bind=conn) as session,
        sync_deployment_tx(session, 'builtin engine seed'),
    ):
        seed_builtin_engines(session)


def post_upgrade() -> None:
    """After the schema is at head: the embedding catalog, the shipped models' engine rows, the
    default project of a fresh install, and the ``core`` library (idempotent: a start with ``core``
    already complete changes nothing; it follows ``OP_CORE_ENCODER`` and creates its vector tables
    as ``op_vector``)."""
    sync_embedding_catalog()
    seed_builtin_models()
    asyncio.run(run_with_engine(bootstrap_default_project(), 'op-migrate', one_shot=True))
    asyncio.run(run_with_engine(ensure_core_library(), 'op-migrate-core', one_shot=True))


def current(settings: DatabaseSettings) -> str | None:
    """The revision the database is at, or ``None`` before the first migration."""
    with _owner_connection(settings) as conn:
        return MigrationContext.configure(conn).get_current_revision()


def check(settings: DatabaseSettings) -> None:
    """Raise when the models and the migrated database differ (``alembic check``)."""
    with _owner_connection(settings) as conn:
        cfg = alembic_config()
        cfg.attributes['connection'] = conn
        command.check(cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('upgrade', 'current', 'check'))
    args = parser.parse_args(argv)
    # post_upgrade seeds rows as the application role, which binds an actor like every transaction
    bind_script_actor(f'database {args.action}')
    settings = DatabaseSettings.from_env()
    if args.action == 'upgrade':
        upgrade(settings)
        post_upgrade()
    elif args.action == 'current':
        sys.stdout.write(f'{current(settings)}\n')
    else:
        check(settings)
    return 0


if __name__ == '__main__':
    sys.exit(main())
