"""Alembic environment: synchronous, on the connection the runner already holds.

The runner is a one-shot script that keeps a session advisory lock on one connection for the
whole run, so the migration runs on that same connection (Alembic cookbook, "Sharing a
Connection across one or more programmatic migration commands") instead of opening its own.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from alembic import context

from src.db.base import Base


if TYPE_CHECKING:
    from sqlalchemy.engine import Connection


importlib.import_module('src.db.models')  # registers every table on Base.metadata
config = context.config
target_metadata = Base.metadata


def _run(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=False,
        # a revision with an autocommit block (CREATE INDEX CONCURRENTLY) must not commit the
        # revisions before it half way (Alembic, MigrationContext.autocommit_block)
        transaction_per_migration=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connection = config.attributes.get('connection')
    if connection is None:
        msg = (
            'no database connection: run migrations through scripts/db/migrate.py, which passes '
            'its locked owner connection in config.attributes["connection"]'
        )
        raise RuntimeError(msg)
    _run(connection)


if context.is_offline_mode():
    msg = 'offline (SQL script) migrations are not supported'
    raise RuntimeError(msg)
run_migrations_online()
