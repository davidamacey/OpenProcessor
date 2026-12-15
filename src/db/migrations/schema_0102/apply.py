"""The steps of revision 0102 in the order they run, up and down (the revision file only calls them).

Every step is idempotent, so the installed-database catch-up may replay it: the table is created only when it is
missing (:func:`~src.db.migrations.create_missing.create_missing`) and the index with ``IF NOT EXISTS``.
``lock_timeout`` bounds the wait for the lock the foreign keys take on ``photos`` and ``projects``, as in revision 0085.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.create_missing import create_missing
from src.db.migrations.schema_0102 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    create_missing(changes.TABLES)
    for statement in changes.INDEXES:
        op.execute(statement)


def downgrade_all() -> None:
    """The table goes with its rows: a caption is made again by the next run."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for table in reversed(changes.TABLES):
        op.execute(f'DROP TABLE IF EXISTS {table.name}')
