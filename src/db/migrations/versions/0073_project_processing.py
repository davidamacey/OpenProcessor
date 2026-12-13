"""The processing choice of a project: which stages of the photo pipeline it runs.

Revision ID: 0073_project_processing
Revises: 0072_model_suppression_settings

Plan 10 card P1. ``project_settings.processing`` holds ``{"preset": "<name>", "stages": {"<stage>":
bool, ...}}`` (``src/domain/processing_choice.py``); NULL is "no choice stored", which reads as the
preset ``full``, today's behaviour for both kinds, so no existing row changes meaning. A library's
``faces`` stage is its ``library.faces_enabled`` setting and is never stored here.

A nullable column with no default is a catalog-only change: PostgreSQL does not rewrite the table
(https://www.postgresql.org/docs/18/sql-altertable.html, "Notes"). The column is read and written
under the settings row's one revision, so it needs no index, trigger or grant of its own: the table's
row-level security and grants cover it. The shape is checked by the reader, which fails closed
(a stored document that breaks the rules answers 409 ``processing_invalid`` and is never repaired),
not by a CHECK that would have to repeat the stage vocabulary.

Official documentation read: PostgreSQL 18 ALTER TABLE (ADD COLUMN, DROP COLUMN, Notes on table
rewrites) and the JSON types (``jsonb``) (https://www.postgresql.org/docs/18/datatype-json.html);
Alembic operations (``op.execute``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from alembic import op


revision = '0073_project_processing'
down_revision = '0072_model_suppression_settings'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute('ALTER TABLE project_settings ADD COLUMN IF NOT EXISTS processing jsonb NULL')


def downgrade() -> None:
    op.execute('ALTER TABLE project_settings DROP COLUMN processing')
