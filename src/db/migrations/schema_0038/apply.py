"""The statements of revision 0038 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0038 import (
    changes,
    functions,
    indexes,
    security as user_security,
    tables,
)


def upgrade_all() -> None:
    """The wider audit list, the tables with their policies, the indexes, then the functions (a SQL body is
    checked against the catalogue when it is made, so the tables come first) and the triggers."""
    for statement in changes.widen_statements():
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    user_security.create_policies()
    for statement in (
        *tables.FOREIGN_KEY_INDEXES,
        *indexes.INDEXES,
        *functions.UPGRADE_STATEMENTS,
        *functions.TRIGGER_STATEMENTS,
    ):
        op.execute(statement)


def downgrade_all() -> None:
    """The triggers and functions (the old binding is made again), the tables (their indexes and policies go
    with them; the index on ``users`` is dropped), then the old audit list ``NOT VALID``."""
    for statement in functions.DROP_TRIGGER_STATEMENTS:
        op.execute(statement)
    for statement in functions.DOWNGRADE_STATEMENTS:
        op.execute(statement)
    op.execute(indexes.DROP_USERS_INDEX)
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.narrow_statements():
        op.execute(statement)
