"""The privacy row, the plate readings of a video, "is a vehicle following me", and the burned copies of what leaves.

Revision ID: 0082_privacy_and_video_reads
Revises: 0081_plate_lookalike_keys

Plan 15 card PV0 (``docs/design/v080_rust/15_plates_vehicles_privacy_plan.md`` sections 4.2, 4.3, 4.8 and 4.10):

* ``plate_text_policies`` becomes ``privacy_policies`` (constraints, trigger and policy with it, as 0076 renamed it),
  ``mode`` becomes ``plate_mode`` and six columns hold the display action of faces and plates on each surface, every one
  ``show``;
* ``video_still_boxes`` gains the source ``region``, the link to the object's box, the folded reading and the generated
  search keys of it (``txt.lookalike_key``, ``txt.deletion_keys``); ``still_box_texts`` holds the per-reader readings;
* ``video_object_tracks`` gains the time and place of a track, its sampled boxes and its best still's box;
* the analyser kinds ``video_track_places`` and ``video_object_reads`` and the index of the follow-up sweep's work list;
* ``following_alerts``, ``following_alert_sightings`` and ``following_known``;
* ``outbound_copies``, the burned copies keyed by item, privacy revision, styles and box revision.

Every new table is a project table with the forced row-level security of ``schema_0010``. The downgrade deletes the region
rows (derived data) with their readings, drops the new tables and columns and renames the privacy row back; the analyser
kinds return ``NOT VALID`` because an analyser row is immutable.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``RENAME``, ``ADD CONSTRAINT ... NOT VALID``,
Notes on rewrites; https://www.postgresql.org/docs/18/sql-altertable.html), Generated Columns
(https://www.postgresql.org/docs/18/ddl-generated-columns.html), CREATE INDEX (partial and GIN indexes;
https://www.postgresql.org/docs/18/sql-createindex.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), CREATE POLICY and ALTER POLICY
(https://www.postgresql.org/docs/18/sql-alterpolicy.html), pg_trgm and btree_gin
(https://www.postgresql.org/docs/18/pgtrgm.html, https://www.postgresql.org/docs/18/btree-gin.html); Alembic "Operation
Reference" (https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0082 import apply


revision = '0082_privacy_and_video_reads'
down_revision = '0081_plate_lookalike_keys'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
