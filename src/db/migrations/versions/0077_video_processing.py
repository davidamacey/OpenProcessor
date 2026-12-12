"""The video choice: a library's default, a video's own, and what its stored frames were made with.

Revision ID: 0077_video_processing
Revises: 0076_plate_text_names

Plan 13 card VC1 (``docs/design/v080_rust/13_video_stage_choice_plan.md`` sections 4.2, 4.12 and 4.13).
``project_settings.video_processing`` holds a library's choice of the tasks that run on its videos (NULL reads as the
preset ``full``, what runs today); ``library_videos`` gains the choice a video asked for (``requested_choice``), the
choice, stages and still interval its stored frames were made with (``analysed_choice``, ``analysed_stages``,
``sample_every_s``) and the flag that says a re-analysis starts from zero (``reanalyse_from_zero``) with the losses the person confirmed for it
(``confirmed_losses``) and what an engine's last refusal of its tasks was made under (``refusal_basis``). Every video
analysed so far gets its ``analysed_stages`` from what its version ran; ``analysed_choice`` and ``sample_every_s``
stay NULL (the models are not known; read as 2 s). The partial index ``ix_analysis_ledger_reopen`` serves the nightly
pass that re-opens the refusals of a video's analysis. A video's skipped ``face_detector`` row says ``stage_off``,
the reason a photo's row already has, instead of ``faces_disabled`` (``src/db/migrations/schema_0077/changes.py``
lists every name). The downgrade moves the rows back and drops the columns and the index.

A nullable column, and a ``NOT NULL`` column with a constant default, are catalog-only changes in PostgreSQL 18, so
no table is rewritten. The ledger and ``library_videos`` moves run in key ranges as the owner role, one statement per
range, and are idempotent.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, the Notes on rewrites;
https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX (partial indexes;
https://www.postgresql.org/docs/18/sql-createindex.html), array functions (``array_remove``;
https://www.postgresql.org/docs/18/functions-array.html); Alembic "Operation Reference" (``op.execute``,
``op.get_bind``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0077 import apply


revision = '0077_video_processing'
down_revision = '0076_plate_text_names'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
