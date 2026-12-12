"""The integer key of an object track, and the registry target of a track's appearance vector.

Revision ID: 0080_video_track_vectors
Revises: 0079_video_still_boxes

Plan 14 card TK11a (``docs/design/v080_rust/14_tracker_reid_plan.md`` section 4.8). A track's appearance vector is stored
in a ``video_track`` space of the embedding registry, one vector table per space like every other target, keyed by one
``bigint``. An object track is named by ``(photo_key, track_no)``, so ``video_object_tracks`` gains ``track_key``
(``GENERATED ALWAYS AS IDENTITY``, unique), which is the vector row's ``subject_key``; ``embedding_spaces.target`` gains
``video_track``.

The vector table of a space has no foreign key to its subject (the template cannot know which table its key points to):
the writers that delete tracks delete their vectors in the same transaction, as they do for the frames of a video.

The downgrade drops the column and the index and puts the old target list back ``NOT VALID``: a ``video_track`` space
is a registry row with a vector table, which a downgrade does not delete.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, identity columns and the Notes on rewrites,
``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``; https://www.postgresql.org/docs/18/sql-altertable.html), CREATE
INDEX (https://www.postgresql.org/docs/18/sql-createindex.html); Alembic "Operation Reference" (``op.execute``;
https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0080 import apply


revision = '0080_video_track_vectors'
down_revision = '0079_video_still_boxes'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
