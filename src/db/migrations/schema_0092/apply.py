"""The steps of revision 0092 in the order they run, up and down (the revision file only calls them).

Up: the generated column in the revision's transaction, then, outside it, the index of the column built without
blocking writes (the build drops any index of the name first: the expression index of 0081, or a failed build's
invalid leftover; :mod:`src.db.migrations.concurrent`). Down: the expression index of 0081 built in place of the
column's, then the column dropped. Every step is idempotent, so a re-run after a failure is safe.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations import concurrent
from src.db.migrations.schema_0092 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(changes.ADD_COLUMN_SQL)
    concurrent.build_index(changes.KEY_INDEX, changes.KEY_INDEX_SQL)


def downgrade_all() -> None:
    concurrent.build_index(changes.KEY_INDEX, changes.EXPRESSION_INDEX_SQL)
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(changes.DROP_COLUMN_SQL)
