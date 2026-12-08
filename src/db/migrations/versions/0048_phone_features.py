"""Chapter 17: the HDR kind of a capture, hints and title drafts from phones, and the shared albums' marks.

Revision ID: 0048_phone_features
Revises: 0047_colour_strengths

Chapter 17, lane B17, the one migration of the chapter (INTERFACE section 4). The card names it ``0040_phone_features``
chained after chapter 16's ``0039_phone_sync``; ``0040`` is ``0040_installed_catchup`` and the head was
``0047_colour_strengths`` when the lane started, so this is ``0048``.

* ``photo_capture.hdr_kind`` (``schema_0048/changes.py``): ``none``, ``gain_map``, ``pq``, ``hlg`` or ``NULL``
  (not read yet). T8, the marking function of ``photo_capture`` (``src/db/phone_marks.py``), gains the column in its
  compared list, so a photo whose kind is read, or changes, is marked for the phones; the trigger on the table
  is the one revision 0039 made, only the function is replaced (``CREATE OR REPLACE FUNCTION`` keeps owner and
  privileges), and an ``UPDATE`` that leaves the kind and the other served columns alone marks nothing.
* ``phone_hints (photo_key, kind)`` and ``memory_title_drafts (memory_entity_key)`` (``schema_0048/tables.py``), each
  with ``project_id`` and the forced row-level-security policy of ``schema_0010``; a hint goes with its photo, a draft
  with its memory, and both keep their row, device unnamed, when the phone is forgotten.
* ``phone_sync_checkpoints.kind`` accepts 4 and 5, the feeds of shared albums and their members (marks keep kinds
  1 to 3: a shared album's marks are the album and member marks of its own library).
* ``op_phone_shared_marks``, the ``SECURITY DEFINER`` function that reads those marks across libraries for the
  albums chapter 15's S3 lists (``src/db/phone_marks.py``).

No data step and no backfill: a new column is ``NULL`` until the capture re-read fills it, and the new tables start
empty. The downgrade drops the tables and the column, puts T8's function back as ``0039`` made it, and restores the
checkpoint list ``NOT VALID``.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` without a default, ``ADD CONSTRAINT ... NOT
VALID``, https://www.postgresql.org/docs/18/sql-altertable.html), CREATE TABLE and foreign keys (``ON DELETE SET
NULL``, https://www.postgresql.org/docs/18/sql-createtable.html), CREATE TRIGGER (transition tables allow no column
list, https://www.postgresql.org/docs/18/sql-createtrigger.html), CREATE FUNCTION (``OR REPLACE``, ``SECURITY DEFINER``
safely, https://www.postgresql.org/docs/18/sql-createfunction.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), JSON types (``jsonb_typeof``,
https://www.postgresql.org/docs/18/datatype-json.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0048 import apply


revision = '0048_phone_features'
down_revision = '0047_colour_strengths'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
