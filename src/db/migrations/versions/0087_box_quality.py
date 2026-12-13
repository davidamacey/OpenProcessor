"""A box's sharpness and exposure are stored, so a person can filter out boxes too dark, too bright or too blurry.

Revision ID: 0087_box_quality
Revises: 0086_copy_text_searchable

Plan 17 card CQ14 (``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` section 11). ``detections`` gains
``exposure_dark`` and ``exposure_bright`` (the shares of the box at or below and at or above the engine's grey cuts) and
``region_boxes`` gains ``sharpness``, ``exposure_dark`` and ``exposure_bright``, all ``real NULL``. Two indexes on
``detections`` serve the filters: ``ix_detections_exposure`` (the larger of the two shares) and ``ix_detections_sharpness``
(the absolute Laplacian variance); both are built with ``CREATE INDEX CONCURRENTLY``. The downgrade drops them and the
columns. Details are in ``src/db/migrations/schema_0087/``.

Official documentation read: PostgreSQL 18 ALTER TABLE and CREATE INDEX (https://www.postgresql.org/docs/18/sql-altertable.html,
https://www.postgresql.org/docs/18/sql-createindex.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0087 import apply


revision = '0087_box_quality'
down_revision = '0086_copy_text_searchable'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
