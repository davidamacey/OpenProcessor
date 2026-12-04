"""The statements of revision 0047 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0047 import changes, tables


def upgrade_all() -> None:
    """The table with its policy, the column and function changes, then the indexes of the new table."""
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in (*changes.UP, *changes.INDEXES):
        op.execute(statement)


def downgrade_all() -> None:
    """The table (its indexes go with it), then the array column and the function."""
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.down():
        op.execute(statement)
