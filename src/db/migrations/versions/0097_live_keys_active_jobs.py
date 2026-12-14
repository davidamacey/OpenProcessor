"""Two indexes for two statements that read their table in full.

Revision ID: 0097_live_keys_active_jobs
Revises: 0096_audit_at_covers_subject

``api_keys (user_key) WHERE revoked_at IS NULL`` serves ending every live key of a person, job keys included;
``jobs (kind) WHERE status IN (cancelling, paused, queued, running)`` serves the read of the active bake-offs. The
statements and why: ``src/db/migrations/schema_0097/changes.py``. No table or column changes; the indexes are built
without blocking writes.

Official documentation read: PostgreSQL 18 CREATE INDEX ("Building Indexes Concurrently", partial indexes;
https://www.postgresql.org/docs/18/sql-createindex.html), Partial Indexes
(https://www.postgresql.org/docs/18/indexes-partial.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0097 import apply


revision = '0097_live_keys_active_jobs'
down_revision = '0096_audit_at_covers_subject'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
