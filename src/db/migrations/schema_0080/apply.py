"""The steps of revision 0080 (the revision file only calls them): the integer key of an object track with its unique
index, then the wider list of registry targets. Every step is idempotent, so the installed-database catch-up may
replay it. ``lock_timeout`` bounds the wait for each table lock.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0080 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(changes.ADD_COLUMN)
    op.execute(changes.CREATE_INDEX)
    for statement in changes.WIDEN_TARGETS:
        op.execute(statement)


def downgrade_all() -> None:
    """The list first, then the index and the column: a ``video_track`` space left in a registry keeps its table, and
    the old list then holds only for the rows written since (``NOT VALID``)."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in changes.NARROW_TARGETS:
        op.execute(statement)
    op.execute(changes.DROP_INDEX)
    op.execute(changes.DROP_COLUMN)
