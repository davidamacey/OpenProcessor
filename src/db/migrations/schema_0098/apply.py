"""The steps of revision 0098 (the revision file only calls them): one table and ten columns dropped. Every step is
idempotent (``IF EXISTS``), so the installed-database catch-up may replay it; ``lock_timeout`` bounds each wait for a
table lock."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0098 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.drop_table(changes.TABLE, if_exists=True)
    for statement in changes.drop_columns():
        op.execute(statement)


def downgrade_all() -> None:
    """The columns come back empty (every row held the default: no code ever wrote them) and the table as revision
    0001 made it; ``db-migrate`` applies the grants after every run (``src/db/roles.py``)."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in (*changes.add_columns(), *changes.RESTORE_BUILD_JOB):
        op.execute(statement)
    op.execute(changes.CREATE_TABLE)
    op.execute(changes.CREATE_INDEX)
