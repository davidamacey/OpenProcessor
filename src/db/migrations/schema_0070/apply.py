"""The steps of revision 0070 (the revision file only calls them): the closed list of ``deployment_settings.key``.

The list only grows, so every stored row passes the new check. It is replaced the way PostgreSQL 18 ALTER TABLE
documents (https://www.postgresql.org/docs/18/sql-altertable.html): the old check is dropped, the new one added
``NOT VALID`` and validated. The downgrade deletes the row of the new key first (the link is derived state that the
next sweep records again), then puts the 0060 list back.
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.migrations.schema_0051.changes import swap_check
from src.db.migrations.schema_0060.apply import KEYS_0060


KEY_0070: Final = 'opentranscribe_link'
KEYS_0070: Final = (*KEYS_0060, KEY_0070)
DELETE_ROW_SQL: Final = "DELETE FROM deployment_settings WHERE key = 'opentranscribe_link'"


def widen_statements() -> tuple[str, ...]:
    return swap_check('deployment_settings', 'key', 'key', KEYS_0070)


def narrow_statements() -> tuple[str, ...]:
    return (
        DELETE_ROW_SQL,
        *swap_check('deployment_settings', 'key', 'key', KEYS_0060),
    )


def upgrade_all() -> None:
    for statement in widen_statements():
        op.execute(statement)


def downgrade_all() -> None:
    for statement in narrow_statements():
        op.execute(statement)
