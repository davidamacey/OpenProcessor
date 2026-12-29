"""``detections.obb`` holds the corners of a rotated box, and ``obb`` is a stored stage of the photo choice.

Revision ID: 0114_obb_stage_and_column
Revises: 0113_classify_stage

Plan 34 card J7 (``docs/design/v080_rust/34_engine_families_and_kernels_plan.md``). ``detections.obb`` is a nullable
REAL array of the eight corner values of a rotated box (four ``x, y`` pairs, normalized to the displayed photo),
with a check that an array has eight. The stored ``processing`` documents gain the stage ``obb``, off: it is in no
preset, so nothing starts and nothing is stored that was not before. The steps and their lock behaviour are in
:mod:`src.db.migrations.schema_0114.changes`. The downgrade drops the stored key, the check and the column (the
corners are a model's output, made again by the reprocess scope ``obb``).
"""

from __future__ import annotations

from src.db.migrations.schema_0114 import apply


revision = '0114_obb_stage_and_column'
down_revision = '0113_classify_stage'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
