"""The steps of revision 0085 in the order they run, up and down (the revision file only calls them).

Every step is idempotent, so the installed-database catch-up may replay it: a table is created only when it is
missing (the ``CREATE TABLE`` of :mod:`~src.db.migrations.schema_0010.ddl` has no ``IF NOT EXISTS`` form, so each step
asks the catalogue first), a column or index with ``IF NOT EXISTS``, a constraint dropped and added again.
``lock_timeout`` bounds every wait for a table lock, as in revision 0079.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0051.changes import swap_check
from src.db.migrations.schema_0085 import changes


def _missing(table: ddl.Table) -> bool:
    if op.get_context().as_sql:
        return True
    row = op.get_bind().execute(sa.text('SELECT to_regclass(:name)'), {'name': table.name}).scalar()
    return row is None


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in (*changes.SWAP_FACE_COLUMNS, *changes.ADD_FACE_CHECKS):
        op.execute(statement)
    for table in changes.TABLES:
        if _missing(table):
            ddl.create((table,))
            security.create_policies((table,))
    for statement in changes.INDEXES:
        op.execute(statement)
    for statement in swap_check('analysers', 'kind', 'kind', changes.ANALYSER_KINDS_0085):
        op.execute(statement)
    for statement in swap_check('near_dup_groups', 'reason', 'reason', changes.STACK_REASONS_0085):
        op.execute(statement)


def downgrade_all() -> None:
    """Every object of the upgrade goes. The analyser kinds are an analyser row's, which is immutable and may be named
    by other rows, so the old list returns ``NOT VALID`` (it holds for every row written since). A ``raw_pair`` stack
    becomes an edited copy before the reason list narrows."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(changes.NARROW_REASON_ROWS)
    for statement in swap_check('near_dup_groups', 'reason', 'reason', changes.STACK_REASONS_0084):
        op.execute(statement)
    for statement in swap_check(
        'analysers', 'kind', 'kind', changes.ANALYSER_KINDS_0082, validate=False
    ):
        op.execute(statement)
    for table in reversed(changes.TABLES):
        op.execute(f'DROP TABLE IF EXISTS {table.name}')
    for statement in changes.RESTORE_FACE_COLUMNS:
        op.execute(statement)
