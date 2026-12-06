"""The steps of revision 0057 in the order they run, up and down (the revision file only calls them).

The keys are read as the owner (the catalogue is public). The tables whose key is not yet the wanted form are
changed outside any transaction as ``op_vector``, their owner (``vector_owner.vector_owner_connection``): for
each, the staging index is dropped if a failed run left one, built concurrently, checked valid, and swapped in
as the key. Every step is idempotent, so a failed upgrade is re-run; a table already in the wanted form is left
alone, and nothing to change opens no connection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from alembic import op
from sqlalchemy import text

from src.db.migrations.schema_0057 import changes
from src.db.migrations.vector_owner import vector_owner_connection


if TYPE_CHECKING:
    from sqlalchemy.engine import Connection


def _require_valid(conn: Connection, table: str) -> None:
    name = f'{changes.SCHEMA}.{changes.staging_name(table)}'
    if not conn.execute(text(changes.INDEX_VALID_SQL), {'name': name}).scalar_one_or_none():
        msg = f'the index {name} was not built valid; re-run the upgrade'
        raise RuntimeError(msg)


def _swap_all(*, covered: bool) -> None:
    rows: list[Any] = list(op.get_bind().execute(text(changes.KEYS_SQL)).all())
    todo = [row for row in rows if row.covered is not covered]
    if not todo:
        return
    with (
        op.get_context().autocommit_block(),
        vector_owner_connection('0057', changes.LOCK_TIMEOUT) as conn,
    ):
        for row in todo:
            conn.execute(text(changes.drop_staging(row.table_name)))
            conn.execute(text(changes.create_staging(row.table_name, covered=covered)))
            _require_valid(conn, row.table_name)
            conn.execute(text(changes.swap_key(row.table_name, row.key_name)))


def upgrade_all() -> None:
    _swap_all(covered=True)


def downgrade_all() -> None:
    _swap_all(covered=False)
