"""The live backup pass of a phone: uploads in flight, the pass total, its state and when it began.

Revision ID: 0081_phone_pass_progress
Revises: 0080_privacy_and_video_reads

Lane v8-e2e-backend (the phone's status report carries the running pass, so the web and the phone show "uploading N of
M" and never a state that contradicts the server): ``phone_devices.in_flight``, ``pass_total``, ``pass_state`` and
``pass_started_at``, with a closed list for the state and a check that in-flight never exceeds the total. The columns
default to an idle pass, so a phone that does not report one is served ``idle``.

The downgrade drops the checks and the columns.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` with a constant default, ``ADD CONSTRAINT ...
NOT VALID``, ``VALIDATE CONSTRAINT``, the Notes on rewrites; https://www.postgresql.org/docs/18/sql-altertable.html);
Alembic "Operation Reference" (``op.execute``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0081 import apply


revision = '0081_phone_pass_progress'
down_revision = '0080_privacy_and_video_reads'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
