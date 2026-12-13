"""The uploads a phone has handed over and the server has not finished: ``phone_uploads``.

Revision ID: 0091_phone_uploads
Revises: 0090_export_template_kind

Plan ``docs/design/phone_async_ingest_plan.md`` section 5.1 (lane v8-phone-async-store). The hook that ends a phone's
upload keeps the bytes and answers at once; a ``phone_upload_process`` job does the analysis. This table is the durable
hand-off between them: one row per accepted upload, unique on ``(project_id, content_sha256, role)`` (the content key,
so a repeated hook, a second device with the same bytes or a redelivered job is one row), deleted when its photo is
stored. It is a project table with the forced row-level security of ``schema_0010``. Each index is named for the
statement it serves (``src/db/repos/phone_uploads.py``, Q1 to Q8).

``queue_controls.queue`` is a closed list of every queue (``TaskQueues.ALL``), so it accepts the new queue
``phone_ingest`` that the worker of the upload job consumes. The downgrade deletes a row for it, restores the old
list and drops the table.

Official documentation read: PostgreSQL 18 CREATE TABLE (identity columns, ``ON DELETE SET NULL``;
https://www.postgresql.org/docs/18/sql-createtable.html), CREATE INDEX (partial and unique indexes;
https://www.postgresql.org/docs/18/sql-createindex.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0091 import apply


revision = '0091_phone_uploads'
down_revision = '0090_export_template_kind'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
