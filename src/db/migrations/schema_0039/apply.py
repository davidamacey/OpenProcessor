"""The statements of revision 0039 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0039 import changes, tables


def upgrade_all() -> None:
    """The wider import list, the tables with their policies, their foreign-key indexes."""
    for statement in changes.widen_statements():
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in tables.FOREIGN_KEY_INDEXES:
        op.execute(statement)


def downgrade_all() -> None:
    """The tables (their indexes and policies go with them), then the old import list ``NOT VALID``."""
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.narrow_statements():
        op.execute(statement)
