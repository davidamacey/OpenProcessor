"""Live clips: the stream facts of a Live photo's clip, and prepared copies keyed by photo.

Revision ID: 0041_motion_clips
Revises: 0040_installed_catchup

Lane F2a (chapter 14). Two changes, the same on a fresh database and on an install at ``0040_installed_catchup``:

* the table ``motion_clips`` (``schema_0041/tables.py``): the stream facts of a Live photo's motion clip, by its
  still's ``photo_key``, with ``project_id`` and the forced row-level-security policy of ``schema_0010``;
* ``video_playables`` is keyed by ``photo_key`` (a video's photo or a Live still) instead of
  ``library_videos.video_key`` (``schema_0041/changes.py``). Each existing copy is mapped through
  ``library_videos`` to its photo, so a video's prepared copies keep playing; the old unique key, foreign key
  and index go with the column. Two foreign-key indexes follow (``project_id`` of both tables).

The downgrade drops ``motion_clips`` and puts ``video_key`` back; the copies of a Live clip have no video row
and are deleted (a copy is a cache, made again on request). The restored column is the table's last.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``SET NOT NULL``, ``DROP COLUMN``,
https://www.postgresql.org/docs/18/sql-altertable.html), UPDATE ... FROM
(https://www.postgresql.org/docs/18/sql-update.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0041 import apply


revision = '0041_motion_clips'
down_revision = '0040_installed_catchup'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
