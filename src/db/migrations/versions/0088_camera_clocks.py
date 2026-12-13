"""The clock offset of each camera body, and the digest index that finds a body's photos.

Revision ID: 0088_camera_clocks
Revises: 0087_box_quality

Plan 17 card CQ12 (``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` sections 8 and 13; the plan numbers it
0084, and the coordinator renumbers it at merge if the chain has moved):

* ``camera_clocks``: the seconds a body's clock is off, for all of its photos or for a range of their raw capture times,
  one row per segment. Forced row security as every project table; the unique index
  ``uq_camera_clocks_segment`` (``NULLS NOT DISTINCT``) allows one segment per start of a body;
* ``photo_capture.camera_digest``: the digest of the body's key (its serial, else its make and model), a stored
  generated column, so a plain column is what the application role compares under row security;
* ``ix_photo_capture_camera_digest``: the photos of one body in key order, found by that column, so a body is listed by
  a loose scan, counted and walked in chunks with no sort and no serial on the wire. Built without blocking writes.

The downgrade drops all three.

Official documentation read: PostgreSQL 18 CREATE INDEX (unique indexes with ``NULLS NOT DISTINCT``, "Building
Indexes Concurrently", expression and partial indexes; https://www.postgresql.org/docs/18/sql-createindex.html), Row
Security Policies (https://www.postgresql.org/docs/18/ddl-rowsecurity.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0088 import apply


revision = '0088_camera_clocks'
down_revision = '0087_box_quality'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
