"""The steps of revision 0091 in the order they run, up and down (the revision file only calls them).

Every step is idempotent, so the installed-database catch-up may replay it: the table is created only when it is
missing (the ``CREATE TABLE`` of :mod:`~src.db.migrations.schema_0010.ddl` has no ``IF NOT EXISTS`` form, so the step
asks the catalogue first), each index is ``IF NOT EXISTS`` and the queue check is dropped and made again.
``lock_timeout`` bounds the wait for the lock that the foreign key to ``phone_devices`` takes, as in revision 0080.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0091 import changes, tables


LOCK_TIMEOUT = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""


def _missing(table: ddl.Table) -> bool:
    if op.get_context().as_sql:
        return True
    found = (
        op.get_bind().execute(sa.text('SELECT to_regclass(:name)'), {'name': table.name}).scalar()
    )
    return found is None


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    if _missing(tables.PHONE_UPLOADS):
        ddl.create((tables.PHONE_UPLOADS,))
        security.create_policies((tables.PHONE_UPLOADS,))
    for statement in (*tables.INDEXES, *changes.widen_statements()):
        op.execute(statement)


def downgrade_all() -> None:
    """The queue list returns to its old form (a hold on the new queue is deleted first), then the table goes with its
    indexes and policy. The rows are accepted uploads the server has not finished: a downgrade to a server that has no
    job for them leaves the kept bytes in the store for the store's own reconcile."""
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for statement in changes.narrow_statements():
        op.execute(statement)
    op.execute(f'DROP TABLE IF EXISTS {tables.PHONE_UPLOADS.name}')
