"""The statements of revision 0036 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl
from src.db.migrations.schema_0036 import functions, indexes, locked, owner, seams, security, tables


def upgrade_all() -> None:
    """The functions the policies read, the tables, their policies and indexes, the seam columns, the locked folder and the counter, the owner row."""
    for statement in functions.FUNCTIONS:
        op.execute(statement)
    security.revoke_public_execute()
    ddl.create(tables.TABLES)
    security.create_policies()
    op.execute(functions.AUDIT_TRIGGER_SQL)
    op.execute(functions.USERS_TRIGGER_SQL)
    for statement in (*indexes.UNIQUE_INDEXES, *indexes.INDEXES):
        op.execute(statement)
    for statement in seams.upgrade_statements():
        op.execute(statement)
    for statement in locked.PHOTO_STATE_STATEMENTS:
        op.execute(statement)
    op.execute(locked.claim_kind_statement())
    for statement in locked.counter_statements():
        op.execute(statement)
    owner.create_owner()


def downgrade_all() -> None:
    """The refusal while a lock exists, the counter, the locked folder and the seam columns (their foreign keys
    name ``users``), then the tables in reverse order (their policies
    and indexes go with them), then the functions."""
    op.execute(locked.REFUSE_WHILE_LOCKED)
    for statement in locked.down_counter_statements():
        op.execute(statement)
    op.execute(locked.DOWN_CLAIM_KIND_STATEMENT)
    for statement in locked.DOWN_PHOTO_STATE_STATEMENTS:
        op.execute(statement)
    for statement in seams.downgrade_statements():
        op.execute(statement)
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in functions.DROP_FUNCTIONS:
        op.execute(statement)
