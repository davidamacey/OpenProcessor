"""``library_videos.tracks_reader``: the version of the ``tracks`` reader that stored a video's track.

Revision ID: 0019l_video_tracks_reader
Revises: 0019k_ingest_transient_attempts

A change of the reader (the front's ``tracks`` call, ``TRACKS_READER_VERSION`` in
``src/domain/gps_track.py``) did not reach a video the scan had stored: its row said "unchanged" (same
size, older than the scan) and the old tracks stayed. The scan now reads a video again whose stored
version is not the current one. The column is nullable and has no default: every video stored before
this revision has ``NULL``, which is no current version, so the first scan after the upgrade reads
each of them once and stores the version with the new track.

``ADD COLUMN`` of a nullable column with no default is a catalog change only: PostgreSQL does not
rewrite the table or its indexes (PostgreSQL 18, ALTER TABLE, "ADD COLUMN":
https://www.postgresql.org/docs/18/sql-altertable.html). It takes ``ACCESS EXCLUSIVE`` for that catalog
change only; the owner role's ``lock_timeout`` (60 s, ``src/db/roles.py``) ends a wait behind a long
transaction. No index: the column is read on rows the scan already found by
``uq_library_videos_content_key`` (``known_videos``). Alembic ``op.add_column`` / ``op.drop_column``
(https://alembic.sqlalchemy.org/en/latest/ops.html#alembic.operations.Operations.add_column).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0019l_video_tracks_reader'
down_revision = '0019k_ingest_transient_attempts'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('library_videos', sa.Column('tracks_reader', sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column('library_videos', 'tracks_reader')
