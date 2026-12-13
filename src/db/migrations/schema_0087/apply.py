"""The steps of revision 0087 in the order they run, up and down (the revision file only calls them).

Every step is idempotent, so the installed-database catch-up may replay it: a column with ``IF NOT EXISTS``, an index
dropped (an INVALID leftover of a failed build) and built again. The columns are added in the revision's transaction
under ``lock_timeout``; each index is built in its own autocommit block (PostgreSQL 18 CREATE INDEX, "Building Indexes
Concurrently"). The downgrade drops the indexes first, then the columns.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations import concurrent
from src.db.migrations.schema_0087 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in changes.ADD_COLUMNS:
        op.execute(statement)
    concurrent.build_index(changes.EXPOSURE_INDEX, changes.CREATE_EXPOSURE_INDEX)
    concurrent.build_index(changes.SHARPNESS_INDEX, changes.CREATE_SHARPNESS_INDEX)


def downgrade_all() -> None:
    concurrent.drop_index(changes.SHARPNESS_INDEX)
    concurrent.drop_index(changes.EXPOSURE_INDEX)
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in changes.DROP_COLUMNS:
        op.execute(statement)
