"""The statements of revision 0035 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0035 import indexes, tables


def upgrade_all() -> None:
    """The tables, their row-level-security policies, then the indexes."""
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in indexes.INDEXES:
        op.execute(statement)


def downgrade_all() -> None:
    """The tables, children first; the policies, keys, checks and indexes go with them."""
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
