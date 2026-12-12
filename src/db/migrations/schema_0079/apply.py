"""The steps of revision 0079 (the revision file only calls them): the table of a kept still's boxes with its policy
and indexes, then the three nullable columns. Every step is idempotent, so the installed-database catch-up may replay
it; the table is created only when it is missing (the ``CREATE TABLE`` of :mod:`~src.db.migrations.schema_0010.ddl`
has no ``IF NOT EXISTS`` form, so the step asks the catalogue first) and its policy goes with it.

A nullable column is a catalog-only change in PostgreSQL 18 (https://www.postgresql.org/docs/18/sql-altertable.html,
"Notes"): ``detections`` is rewritten by no statement here. ``lock_timeout`` bounds the wait for the table lock.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0079 import changes


def _table_exists() -> bool:
    if op.get_context().as_sql:
        return False
    row = op.get_bind().execute(sa.text("SELECT to_regclass('public.video_still_boxes')")).scalar()
    return row is not None


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    if not _table_exists():
        ddl.create((changes.VIDEO_STILL_BOXES,))
        security.create_policies((changes.VIDEO_STILL_BOXES,))
    for statement in (*changes.INDEXES, *changes.ADD_COLUMNS):
        op.execute(statement)


def downgrade_all() -> None:
    """The columns, then the table: a still copy left in a labeling project reads as a plain combine copy."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in changes.DROP_COLUMNS:
        op.execute(statement)
    op.execute(changes.DROP_TABLE)
