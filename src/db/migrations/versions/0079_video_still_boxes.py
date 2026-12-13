"""The boxes of a video's kept stills, and what carries a still to a labeling project.

Revision ID: 0079_video_still_boxes
Revises: 0078_pose_and_prompt_stages

Plan 13 card VC7 (``docs/design/v080_rust/13_video_stage_choice_plan.md`` sections 4.10 and 4.13).
``video_still_boxes`` holds one row per box found in a still the analysis kept (``keep_stills``): the source that
found it (``object`` detector, ``pose`` model, ``open_vocab`` prompt pass), its class by name, the track it belongs to
(the number of ``video_object_tracks``, ``NULL`` for none), and the key points or mask outline a source has. It is a
project table: ``project_id``, the forced row-level security of ``schema_0010``, and ``ON DELETE CASCADE`` from the
photo and from the frame, so erasing a video or dropping a frame removes its boxes. ``(video_frame_key, source,
ordinal)`` is unique: a window written again deletes its frames' boxes of the sources it writes and inserts them, so a
frame never holds two sets.

Three nullable columns carry a still to a labeling project: ``video_frames.still_sha256`` (the kept file's SHA-256, which
the landing checks the bytes against), ``detections.track_no`` (the track of a still's box, so an item made from it
joins ``video_object_tracks``) and ``photo_provenance.origin_t_s`` (the still's time in the video, shown with the copy's
origin). No closed list changes: a still copy is provenance kind ``combine``.

The downgrade drops the columns and the table; a still copy left in a labeling project then reads as a plain combine
copy, which it is.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, the Notes on rewrites;
https://www.postgresql.org/docs/18/sql-altertable.html), CREATE TABLE (identity columns, ``REFERENCES ... ON DELETE
CASCADE``; https://www.postgresql.org/docs/18/sql-createtable.html), CREATE POLICY
(https://www.postgresql.org/docs/18/sql-createpolicy.html); Alembic "Operation Reference" (``op.execute``,
``op.get_bind``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0079 import apply


revision = '0079_video_still_boxes'
down_revision = '0078_pose_and_prompt_stages'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
