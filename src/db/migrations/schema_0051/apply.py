"""The statements of revision 0051 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.concurrent import build_index, drop_index
from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0051 import changes, definer, tables


def upgrade_all() -> None:
    """The index of located photos first, built concurrently outside any transaction (a failure leaves nothing
    else done, and a second run drops and builds it again); then, in the revision's one transaction, the wider
    closed lists, the column, the tables with their policies and indexes, and the definer function."""
    build_index(changes.LOCATED_INDEX, changes.LOCATED_INDEX_SQL)
    for statement in (*changes.widen_statements(), *changes.COLUMN_STATEMENTS):
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in (*tables.INDEXES, definer.CREATE_STATEMENT, definer.REVOKE_STATEMENT):
        op.execute(statement)


def downgrade_all() -> None:
    """The function, the tables (their indexes go with them), the column and the old lists, then the index."""
    op.execute(definer.DROP_STATEMENT)
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in (*changes.DROP_COLUMN_STATEMENTS, *changes.narrow_statements()):
        op.execute(statement)
    drop_index(changes.LOCATED_INDEX)
