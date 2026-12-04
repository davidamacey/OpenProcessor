"""Video sweeps: the partial index the OpenTranscribe refresh sweep reads the ``speech`` rows through.

Revision ID: 0042_video_sweeps
Revises: 0041_motion_clips

Chapter 14, lane c14-sweeps. One partial index, no table and no column. ``ix_video_captions_speech`` on
``video_captions (project_id, caption_key) WHERE source = 'speech'`` serves the sweep that starts a refresh for the
transcripts read more than a week ago (``video_transcripts.TO_REFRESH_SQL``, plan test V38): the statement names
``source = 'speech'`` and pages by ``caption_key``, so the planner walks only the project's transcripts, in key order,
and stops at the page. ``ix_video_captions_project_id`` (the foreign-key index) holds every source of the project,
so the same page read all of its subtitle and caption rows too (7,000 rows for a page of 200 in the plan test).

The table is filled in a live library, so the index is built with ``CREATE INDEX CONCURRENTLY`` in its own
autocommit block (``src/db/migrations/concurrent.py``, the pattern of ``0032_understanding_indexes``). The
downgrade drops it, concurrently.

Written against the id ``0041_motion_clips`` (lane F2a's revision); ``0040_installed_catchup`` precedes it.

Official documentation read: PostgreSQL 18 CREATE INDEX (building indexes concurrently,
https://www.postgresql.org/docs/18/sql-createindex.html), 11.8 Partial Indexes
(https://www.postgresql.org/docs/18/indexes-partial.html); Alembic autocommit_block
(https://alembic.sqlalchemy.org/en/latest/api/runtime.html#alembic.runtime.migration.MigrationContext.autocommit_block).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0042_video_sweeps'
down_revision = '0041_motion_clips'
branch_labels = None
depends_on = None

SPEECH_INDEX = (
    'CREATE INDEX CONCURRENTLY ix_video_captions_speech ON video_captions (project_id, caption_key) '
    "WHERE source = 'speech'"
)


def upgrade() -> None:
    build_index('ix_video_captions_speech', SPEECH_INDEX)


def downgrade() -> None:
    drop_index('ix_video_captions_speech')
