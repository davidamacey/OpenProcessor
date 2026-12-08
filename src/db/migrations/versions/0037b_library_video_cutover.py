"""Library video cut-over: drop what a video's own id, trash and claim subject left behind.

Revision ID: 0037b_library_video_cutover
Revises: 0037_library_video

Chapter 14, lane L-VI1b, the lane's last commit. A video is a photo (``0037_library_video``) and every reader of
``library_videos.video_id``, ``library_videos.trashed_at`` and ``claims.subject_video_key`` was moved to the photo
paths by the commits before this one, so the drops can run: the two columns of ``library_videos`` with
``uq_library_videos_video_id`` and ``ix_library_videos_trashed``, and the claims column with the ``media_subject``
check (rewritten to ``subject_kind <> 'media' OR photo_key IS NOT NULL``). ``ix_library_videos_size`` and
``uq_claims_op_subject`` name dropped columns, so each is made again as ``INTERFACE.md`` section 4 says. A claim
is append-only: the revision refuses, naming the count, while one names a video.

Statements: ``schema_0037/cutover.py``. The unique index on ``claims`` is built in the revision's transaction,
so the table is locked for the build; the upgrade is offline work. The downgrade re-adds the columns empty (every
video untrashed, with a new ``video_id``) and says so in the log.

Official documentation read: PostgreSQL 18 ALTER TABLE, "DROP COLUMN" (an index or constraint that involves the
column goes with it), CREATE INDEX and "NULLS NOT DISTINCT" (https://www.postgresql.org/docs/18/sql-createindex.html).
"""

from __future__ import annotations

import logging

from alembic import op

from src.db.migrations.schema_0037 import cutover


revision = '0037b_library_video_cutover'
down_revision = '0037_library_video'
branch_labels = None
depends_on = None

logger = logging.getLogger('alembic.runtime.migration')


def upgrade() -> None:
    for statement in cutover.UP:
        op.execute(statement)


def downgrade() -> None:
    logger.warning(
        '0037b downgrade adds library_videos.video_id and trashed_at back empty: every video is '
        'untrashed and has a new video_id'
    )
    for statement in cutover.DOWN:
        op.execute(statement)
