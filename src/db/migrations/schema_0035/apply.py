"""The statements of revision 0035 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0035 import tables


def upgrade_all() -> None:
    """The tables, then their row-level-security policies."""
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)


def downgrade_all() -> None:
    """The tables, children first; the policies, keys and checks go with them."""
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
