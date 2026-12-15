"""The steps of revision 0099 (the revision file only calls them): three tables, their trigger function and eleven
columns dropped. Every step is idempotent (``IF EXISTS``), so the installed-database catch-up may replay it;
``lock_timeout`` bounds each wait for a table lock."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0099 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    # the columns first: cluster_partitions.calibration_id holds the only key into a dropped table
    for statement in changes.drop_columns():
        op.execute(statement)
    for table in changes.TABLES:
        op.drop_table(table, if_exists=True)
    op.execute(f'DROP FUNCTION IF EXISTS {changes.FUNCTION}')


def downgrade_all() -> None:
    """The tables come back empty as revision 0098 had them, the columns empty (no code ever wrote them) with their
    checks, keys and indexes; ``db-migrate`` applies the grants after every run (``src/db/roles.py``)."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in (
        *changes.RESTORE_CALIBRATIONS,
        *changes.RESTORE_BACKEND_VALIDATIONS,
        *changes.RESTORE_EVALUATIONS,
        *changes.add_columns(),
        *changes.RESTORE_COLUMN_RULES,
    ):
        op.execute(statement)
