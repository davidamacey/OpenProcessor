"""The statements of revision 0048 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0048 import changes, tables


def upgrade_all() -> None:
    """The column and the wider checkpoint list, then the tables with their policies and foreign-key indexes."""
    for statement in changes.UP:
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in tables.FOREIGN_KEY_INDEXES:
        op.execute(statement)


def downgrade_all() -> None:
    """The tables (their indexes and policies go with them), then the column and the old checkpoint list."""
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.DOWN:
        op.execute(statement)
