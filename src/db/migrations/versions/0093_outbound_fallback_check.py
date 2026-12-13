"""A burned copy names a fallback only with the method ``full``: the check no longer passes a missing method.

Revision ID: 0093_outbound_fallback_check
Revises: 0092_box_state_text_key

Revision 0082's ``ck_outbound_copies_fallback`` was ``fallback IS NULL OR (method = 'full' AND fallback IN (...))``; with a
NULL ``method`` that is NULL, which a CHECK constraint accepts, so a copy with a fallback and no method was stored. The
check is made again with ``method IS NOT DISTINCT FROM 'full'``. The downgrade puts the old expression back.

Official documentation read: PostgreSQL 18 Check Constraints (https://www.postgresql.org/docs/18/ddl-constraints.html),
ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``;
https://www.postgresql.org/docs/18/sql-altertable.html), comparison predicates (``IS NOT DISTINCT FROM``;
https://www.postgresql.org/docs/18/functions-comparison.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0093 import apply


revision = '0093_outbound_fallback_check'
down_revision = '0092_box_state_text_key'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
