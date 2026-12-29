"""The steps of revision 0114, in order: the column and its check under a bounded lock wait, the check validated
outside the transaction, then the stored stage key. The downgrade drops the key, then the check and the column."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0114 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in changes.ADD_COLUMN:
        op.execute(statement)
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{changes.LOCK_TIMEOUT}'")
        try:
            op.execute(changes.VALIDATE)
        finally:
            op.execute('RESET lock_timeout')
    op.execute(
        f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'"
    )  # a new transaction after the block
    op.execute(changes.STAGE_UP)


def downgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(changes.STAGE_DOWN)
    for statement in changes.DROP_COLUMN:
        op.execute(statement)
