"""The look-alike key of a photo's plate reading as a stored column, and the index on it.

Revision ID: 0091_box_state_text_key
Revises: 0090_export_template_kind

Plan 15 section 4.6 (``docs/design/v080_rust/15_plates_vehicles_privacy_plan.md``). Revision 0081 indexed the expression
``txt.lookalike_key(text_fold)``; ``txt.lookalike_key`` is not ``LEAKPROOF`` (only a superuser may set it), so under the
forced row-level security the application role cannot use the index as a condition and a read by key filters every plate
row of the project. ``box_state.text_key`` is the key as a stored generated column (the pattern of
``video_still_boxes.text_key``), and ``ix_box_state_text_key`` is rebuilt on it, without blocking writes. The downgrade
puts the expression index back and drops the column.

Official documentation read: PostgreSQL 18 Row Security Policies (https://www.postgresql.org/docs/18/ddl-rowsecurity.html),
ALTER TABLE (generated stored columns; https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX ("Building
Indexes Concurrently"; https://www.postgresql.org/docs/18/sql-createindex.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0091 import apply


revision = '0091_box_state_text_key'
down_revision = '0090_export_template_kind'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
