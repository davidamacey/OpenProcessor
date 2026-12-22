"""A music track records that its analysis was queued.

Revision ID: 0109_music_analysis_queued
Revises: 0108_erasure_redrive

An uploaded track is queued for analysis once. Where slideshow videos are off nothing is queued, and the
library queues it later, when they are on. A track whose analysis was queued and failed is not queued
again, and a finished job row does not last (the reaper removes it), so the track keeps the time.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` of a nullable column with no
default does not rewrite the table; https://www.postgresql.org/docs/18/sql-altertable.html); Alembic
"Operation Reference" (``add_column``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0109_music_analysis_queued'
down_revision = '0108_erasure_redrive'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        'music_tracks', sa.Column('analysis_queued_at', sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column('music_tracks', 'analysis_queued_at')
