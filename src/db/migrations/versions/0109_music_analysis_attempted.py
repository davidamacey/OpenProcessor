"""A music track records that its analysis was attempted.

Revision ID: 0109_music_analysis_attempted
Revises: 0108_erasure_redrive

Where slideshow videos are off no analysis is queued, and the library queues the waiting uploads later,
when they are on. The analysis job records on the track that it ran. A track whose analysis ran and
failed is not queued again; one whose job never ran (the broker was down, or it waited too long) is.
A finished job row does not last (the reaper removes it), so the track keeps the time.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` of a nullable column with no
default does not rewrite the table; https://www.postgresql.org/docs/18/sql-altertable.html); Alembic
"Operation Reference" (``add_column``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0109_music_analysis_attempted'
down_revision = '0108_erasure_redrive'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        'music_tracks',
        sa.Column('analysis_attempted_at', sa.DateTime(timezone=True), nullable=True),
        if_not_exists=True,  # a rerun over a database already at head changes nothing
    )


def downgrade() -> None:
    op.drop_column('music_tracks', 'analysis_attempted_at')
