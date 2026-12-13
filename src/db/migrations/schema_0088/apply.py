"""The steps of revision 0088 in the order they run, up and down (the revision file only calls them).

Every step is idempotent, so the installed-database catch-up may replay it: the table is created only when it is
missing (the ``CREATE TABLE`` of :mod:`~src.db.migrations.schema_0010.ddl` has no ``IF NOT EXISTS`` form, so the step
asks the catalogue first), the unique index with ``IF NOT EXISTS``. The index of ``photo_capture`` is built last,
outside the revision's transaction and without blocking writes; a failed build leaves an invalid index that the
next run drops first (:mod:`src.db.migrations.concurrent`). ``lock_timeout`` bounds every wait for a lock, as in
revision 0079. The generated digest column of ``photo_capture`` is added before the index and dropped after it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations import concurrent
from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0088 import changes


def _missing(table: ddl.Table) -> bool:
    if op.get_context().as_sql:
        return True
    row = op.get_bind().execute(sa.text('SELECT to_regclass(:name)'), {'name': table.name}).scalar()
    return row is None


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for table in changes.TABLES:
        if _missing(table):
            ddl.create((table,))
            security.create_policies((table,))
    op.execute(changes.SEGMENT_INDEX_SQL)
    op.execute(changes.ADD_DIGEST_COLUMN_SQL)
    concurrent.build_index(changes.DIGEST_INDEX, changes.DIGEST_INDEX_SQL)


def downgrade_all() -> None:
    """Every object of the upgrade goes: the index of ``photo_capture`` first (outside the transaction), then its
    digest column, then the table with its policy."""
    concurrent.drop_index(changes.DIGEST_INDEX)
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(changes.DROP_DIGEST_COLUMN_SQL)
    for table in reversed(changes.TABLES):
        op.execute(f'DROP TABLE IF EXISTS {table.name}')
