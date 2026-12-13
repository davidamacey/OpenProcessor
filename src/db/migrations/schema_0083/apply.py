"""The steps of revision 0083 (the revision file only calls them): four columns, then their two checks. Every step is
idempotent, so the installed-database catch-up may replay it. ``lock_timeout`` bounds the wait for the table lock."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0083 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in (*changes.ADD_COLUMNS, *changes.ADD_CHECKS):
        op.execute(statement)


def downgrade_all() -> None:
    """The checks, then the columns: the pass of a phone is live state, so nothing is lost that the next report
    does not write again."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in (*changes.DROP_CHECKS, *changes.DROP_COLUMNS):
        op.execute(statement)
