"""The frozen statements of revision 0096 (the revision file only calls :mod:`apply`).

``audit_events`` is read under the forced row-level policy ``p_audit_events_read``: the deployment scope, or
``subject_user_key`` equal to the bound person. A time window of the log (``at >= now() - interval ...``) read as the
application role therefore needs ``subject_user_key`` of every row it visits. ``ix_audit_events_at`` holds only
``(at DESC, event_key DESC)``, so each row of it costs a heap fetch to test the policy, and PostgreSQL 18 prefers a skip
scan of ``ix_audit_events_subject`` over it (measured by ``tests/db/test_accounts_plans.py``). Covering the policy column
with ``INCLUDE`` lets the index answer the policy test from its own entries (an index-only scan with ``at`` as the
leading index condition), and keeps the keyset order of the audit page.

The index is rebuilt under its own name without blocking writes; the build drops any index of the name first (the old
index, or a failed build's invalid leftover). The downgrade builds the index of revision 0036 back.
"""

from __future__ import annotations

from typing import Final


INDEX: Final = 'ix_audit_events_at'
CREATE_SQL: Final = (
    f'CREATE INDEX CONCURRENTLY {INDEX} ON audit_events (at DESC, event_key DESC) '
    'INCLUDE (subject_user_key)'
)
#: What revision 0036 built, for the downgrade.
PREVIOUS_SQL: Final = f'CREATE INDEX CONCURRENTLY {INDEX} ON audit_events (at DESC, event_key DESC)'
