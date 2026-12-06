"""The steps of revision 0060 (the revision file only calls them): the closed list of ``deployment_settings.key``.

The list only grows, so every stored row passes the new check. It is replaced the way PostgreSQL 18 ALTER TABLE
documents (https://www.postgresql.org/docs/18/sql-altertable.html): the old check is dropped, the new one added
``NOT VALID`` and validated. The lists are frozen copies: a released revision never reads a constant that may change.
The downgrade deletes the row of the new key first (the idle-unload markers, derived state that the next pass
records again), then puts the old list back.
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.migrations.schema_0051.changes import swap_check


KEYS_0001: Final = (
    'local_vlm_desired',
    'vlm_paused_for_training',
    'active_serving_profile',
    'upgrade_state',
)
KEY_0060: Final = 'triton_model_residency'
KEYS_0060: Final = (*KEYS_0001, KEY_0060)
DELETE_ROW_SQL: Final = "DELETE FROM deployment_settings WHERE key = 'triton_model_residency'"


def widen_statements() -> tuple[str, ...]:
    return swap_check('deployment_settings', 'key', 'key', KEYS_0060)


def narrow_statements() -> tuple[str, ...]:
    return (
        DELETE_ROW_SQL,
        *swap_check('deployment_settings', 'key', 'key', KEYS_0001),
    )


def upgrade_all() -> None:
    for statement in widen_statements():
        op.execute(statement)


def downgrade_all() -> None:
    for statement in narrow_statements():
        op.execute(statement)
