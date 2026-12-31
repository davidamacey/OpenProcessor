"""The steps of revision 0115 in the order they run, up and down (the revision file only calls them).

The table is created only when it is missing (:func:`~src.db.migrations.create_missing.create_missing`, which also
gives it the forced project policy) and each index only when it is missing, so the installed-database catch-up may
replay the revision.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.create_missing import create_missing
from src.db.migrations.schema_0115 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    create_missing(changes.TABLES)
    for statement in changes.INDEXES:
        op.execute(statement)


def downgrade_all() -> None:
    """The rows are places held by uploads in progress; nothing lasting goes with them."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for table in reversed(changes.TABLES):
        op.execute(f'DROP TABLE IF EXISTS {table.name}')
