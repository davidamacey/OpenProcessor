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
``op_app`` only and just checks ``core``). Last it repairs class renames made before the former
names were recorded (:mod:`src.services.classes.rename_repair`), which never fails the step.

While a restore's swap journal is open (``maintenance/state.json``) ``upgrade`` changes nothing
and succeeds: the live database is the swap's (closed, renamed away, then the restored one, which
the restore migrated to this image's head before the journal was written). Failing there stopped
every service that waits on this step, the backup worker that finishes the swap among them
(C11-9). A maintenance file that cannot be read refuses the run.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from alembic import command
from alembic.runtime.migration import MigrationContext
from sqlalchemy.orm import Session

from src.config.database import DatabaseSettings
from src.db.engine import one_off_connection, run_with_engine
from src.db.schema_check import swap_journal_open
from src.db.schema_upgrade import alembic_config, owner_connection, upgrade
from src.db.session import sync_deployment_tx
from src.services.classes.rename_repair import repair_renamed_classes
from src.services.core_library import ensure_core_library
from src.services.embedding_spaces.catalog import sync_catalog
from src.services.projects.bootstrap import bootstrap_default_project
from src.services.projects.script_binding import bind_script_actor
from src.services.training.builtin_engines import seed_builtin_engines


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
    as ``op_vector``). Then the repair of earlier class renames, which queues rebuilds and cannot
    fail the upgrade."""
    sync_embedding_catalog()
    seed_builtin_models()
    asyncio.run(run_with_engine(bootstrap_default_project(), 'op-migrate', one_shot=True))
    asyncio.run(run_with_engine(ensure_core_library(), 'op-migrate-core', one_shot=True))
    repair_renamed_classes()


def current(settings: DatabaseSettings) -> str | None:
    """The revision the database is at, or ``None`` before the first migration."""
    with owner_connection(settings) as conn:
        return MigrationContext.configure(conn).get_current_revision()


def check(settings: DatabaseSettings) -> None:
    """Raise when the models and the migrated database differ (``alembic check``)."""
    with owner_connection(settings) as conn:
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
        if swap_journal_open():
            sys.stdout.write('upgrade skipped: a restore is swapping the database\n')
            return 0
        upgrade(settings)
        post_upgrade()
    elif args.action == 'current':
        sys.stdout.write(f'{current(settings)}\n')
    else:
        check(settings)
    return 0


if __name__ == '__main__':
    sys.exit(main())
