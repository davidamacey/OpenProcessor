"""The statements of revision 0036 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl
from src.db.migrations.schema_0036 import functions, indexes, owner, seams, security, tables


def upgrade_all() -> None:
    """The functions the policies read, the tables, their policies and indexes, the seam columns, the owner row."""
    for statement in functions.FUNCTIONS:
        op.execute(statement)
    security.revoke_public_execute()
    ddl.create(tables.TABLES)
    security.create_policies()
    for statement in (*indexes.UNIQUE_INDEXES, *indexes.INDEXES):
        op.execute(statement)
    for statement in seams.upgrade_statements():
        op.execute(statement)
    owner.create_owner()


def downgrade_all() -> None:
    """The seam columns first (their foreign keys name ``users``), the tables in reverse order (their policies
    and indexes go with them), then the functions."""
    for statement in seams.downgrade_statements():
        op.execute(statement)
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in functions.DROP_FUNCTIONS:
        op.execute(statement)
