"""What revision 0038 changes in a table that exists: the closed list of ``audit_events.kind``.

The new list is ``access.AUDIT_KINDS`` (the thirteen sharing kinds are its tail); the downgrade restores the
list without them ``NOT VALID`` so an audit row of a sharing kind is not deleted (PostgreSQL 18, ALTER TABLE,
``ADD CONSTRAINT ... NOT VALID``).
"""

from __future__ import annotations

from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0036 import access


_AUDIT = ('audit_events', 'kind', 'kind')
PREVIOUS_AUDIT_KINDS = tuple(k for k in access.AUDIT_KINDS if k not in access.SHARING_AUDIT_KINDS)


def widen_statements() -> tuple[str, ...]:
    return swap_check(*_AUDIT, access.AUDIT_KINDS)


def narrow_statements() -> tuple[str, ...]:
    return swap_check(*_AUDIT, PREVIOUS_AUDIT_KINDS, ' NOT VALID')
