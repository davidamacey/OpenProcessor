"""The steps of revision 0103 (the revision file only calls them): two closed lists grow by one name each.

``deployment_settings.key`` gains ``server_settings`` and ``audit_events.kind`` gains ``server_settings_changed``. Both
lists only grow, so every stored row passes the new check. Each is replaced the way PostgreSQL 18 ALTER TABLE documents
(https://www.postgresql.org/docs/18/sql-altertable.html): the old check is dropped, the new one added ``NOT VALID`` and
validated. The lists are frozen copies: a released revision never reads a constant that may change.

The downgrade deletes the ``server_settings`` row first (the administrator's own values: the table's check would refuse
it, and the revision before this one has no reader for it), then puts the old lists back. The audit log is append only
(a trigger refuses ``DELETE``), so its old check goes back ``NOT VALID``: rows already written stay, new ones are held
to the old list.
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.migrations.schema_0036 import access
from src.db.migrations.schema_0051.changes import swap_check
from src.db.migrations.schema_0070.apply import KEYS_0070


KEY_0103: Final = 'server_settings'
KEYS_0103: Final = (*KEYS_0070, KEY_0103)
AUDIT_KIND_0103: Final = 'server_settings_changed'
AUDIT_KINDS_0102: Final = tuple(access.AUDIT_KINDS)
AUDIT_KINDS_0103: Final = (*AUDIT_KINDS_0102, AUDIT_KIND_0103)
DELETE_ROW_SQL: Final = "DELETE FROM deployment_settings WHERE key = 'server_settings'"


def widen_statements() -> tuple[str, ...]:
    return (
        *swap_check('deployment_settings', 'key', 'key', KEYS_0103),
        *swap_check('audit_events', 'kind', 'kind', AUDIT_KINDS_0103),
    )


def narrow_statements() -> tuple[str, ...]:
    return (
        DELETE_ROW_SQL,
        *swap_check('deployment_settings', 'key', 'key', KEYS_0070),
        *swap_check('audit_events', 'kind', 'kind', AUDIT_KINDS_0102, validate=False),
    )


def upgrade_all() -> None:
    for statement in widen_statements():
        op.execute(statement)


def downgrade_all() -> None:
    for statement in narrow_statements():
        op.execute(statement)
