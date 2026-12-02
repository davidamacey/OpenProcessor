"""The statements of revision 0034 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl
from src.db.migrations.schema_0034 import changes, indexes, tables


def upgrade_all() -> None:
    """The wider lists, the tables, then the indexes (they read the new tables)."""
    for statement in changes.widen_statements():
        op.execute(statement)
    ddl.create(tables.TABLES)
    for statement in indexes.INDEXES:
        op.execute(statement)


def downgrade_all() -> None:
    """The tables (their indexes go with them), then the old lists."""
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.narrow_statements():
        op.execute(statement)
