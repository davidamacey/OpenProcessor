"""The audit log's time index covers the column its read policy tests.

Revision ID: 0096_audit_at_covers_subject
Revises: 0095_plate_search_reads

Under the forced policy ``p_audit_events_read`` (``subject_user_key`` of the bound person, or the deployment scope) a
read of a time window of ``audit_events`` visited a heap row for each entry of ``ix_audit_events_at`` to test the policy,
and PostgreSQL 18 chose a skip scan of ``ix_audit_events_subject`` instead. ``ix_audit_events_at`` is rebuilt with
``INCLUDE (subject_user_key)`` so the policy is answered by the index alone. The statements and why:
``src/db/migrations/schema_0096/changes.py``. No table or column changes; the index is built without blocking writes.

Official documentation read: PostgreSQL 18 CREATE INDEX (``INCLUDE``, "Building Indexes Concurrently";
https://www.postgresql.org/docs/18/sql-createindex.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), Index-Only Scans and Covering Indexes
(https://www.postgresql.org/docs/18/indexes-index-only-scans.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0096 import apply


revision = '0096_audit_at_covers_subject'
down_revision = '0095_plate_search_reads'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
