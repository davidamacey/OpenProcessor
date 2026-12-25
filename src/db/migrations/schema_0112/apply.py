"""The steps of revision 0112 in the order they run, up and down (the revision file only calls them).

The table is created only when it is missing (:func:`~src.db.migrations.create_missing.create_missing`) and the check
is dropped and added again, so the installed-database catch-up may replay the revision.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.create_missing import create_missing
from src.db.migrations.schema_0051.changes import swap_check
from src.db.migrations.schema_0112 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    create_missing(changes.TABLES)
    op.execute(changes.TO_REBUILD_INDEX_SQL)
    for statement in swap_check('deployment_settings', 'key', 'key', changes.KEYS_0112):
        op.execute(statement)


def downgrade_all() -> None:
    """The former names go with the table, and the repair's mark with the key that allowed it."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(changes.DELETE_ROW_SQL)
    for statement in swap_check('deployment_settings', 'key', 'key', changes.KEYS_0111):
        op.execute(statement)
    for table in reversed(changes.TABLES):
        op.execute(f'DROP TABLE IF EXISTS {table.name}')
