"""Where a video's presentation starts on its container's timeline: ``library_videos.start_offset_s``.

Revision ID: 0061_video_start_offset
Revises: 0060_triton_model_residency

Lane c-remuxoffset (tracker row B.2). Every stored video time counts from FFmpeg's ``start_time``, the earliest start
of the file's audio and video streams (lane c-ptsbase, ``ANALYSIS_VERSION`` 7). A browser that plays the container's own
timeline (WebKit on an MP4 whose picture opens with an empty edit, ISO/IEC 14496-12 section 8.6.6 ``elst`` entry with
``media_time`` -1) counts the empty part, so the same frame is at ``start_time`` seconds later there than in a stored
time. The tracks reader (``tracks@9``) now reads that start from the edit lists of the audio and video tracks, and the
scan keeps it in one nullable ``real`` column: the video wire model serves it and the player decides, from the
element's own duration, whether its timeline counts the start (``frontend/src/lib/library/timelineShift.ts``).

``NULL`` means the file's boxes were not read (another container, a track too long to decode, or a video stored before
``tracks@9``, which the hourly scan reads again). A start is never negative, so a check says so. A nullable column
with no default is a catalogue change in PostgreSQL 18 and rewrites nothing. No index, grant or policy changes: the
column is read with the row by ``video_key``. The downgrade drops the check and the column.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``ADD CONSTRAINT``,
https://www.postgresql.org/docs/18/sql-altertable.html); ISO/IEC 14496-12 section 8.6.6 (Edit List Box); the HTML
Standard, section 4.8.11.8 "Media resources with multiple media tracks" and 4.8.11.9 "Timelines"
(https://html.spec.whatwg.org/multipage/media.html#timeline).
"""

from __future__ import annotations

from alembic import op


revision = '0061_video_start_offset'
down_revision = '0060_triton_model_residency'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute('ALTER TABLE library_videos ADD COLUMN IF NOT EXISTS start_offset_s real')
    op.execute(
        'ALTER TABLE library_videos DROP CONSTRAINT IF EXISTS ck_library_videos_start_offset_s'
    )
    op.execute(
        'ALTER TABLE library_videos ADD CONSTRAINT ck_library_videos_start_offset_s '
        'CHECK (start_offset_s IS NULL OR start_offset_s >= 0)'
    )


def downgrade() -> None:
    op.execute(
        'ALTER TABLE library_videos DROP CONSTRAINT ck_library_videos_start_offset_s, '
        'DROP COLUMN start_offset_s'
    )
