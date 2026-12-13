"""The steps of revision 0093 in the order they run, up and down (the revision file only calls them).

The check is dropped and made again ``NOT VALID``, then validated (PostgreSQL 18 ALTER TABLE: the validation takes a lock
that does not block writes). Every step is idempotent. ``lock_timeout`` bounds the wait for the table lock.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0093 import changes


def _swap(expression: str, *, validate: bool) -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    op.execute(f'ALTER TABLE outbound_copies DROP CONSTRAINT IF EXISTS {changes.CONSTRAINT}')
    op.execute(
        f'ALTER TABLE outbound_copies ADD CONSTRAINT {changes.CONSTRAINT} CHECK ({expression}) NOT VALID'
    )
    if validate:
        op.execute(f'ALTER TABLE outbound_copies VALIDATE CONSTRAINT {changes.CONSTRAINT}')


def upgrade_all() -> None:
    _swap(changes.NEW_CHECK, validate=True)


def downgrade_all() -> None:
    _swap(changes.OLD_CHECK, validate=True)
