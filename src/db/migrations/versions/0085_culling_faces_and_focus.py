"""The face scores that replace ``eyes_open``, the per-photo face counts, the focus grid, and the ``raw_pair`` stack.

Revision ID: 0085_culling_faces_and_focus
Revises: 0084_photo_library_preset

Plan 17 card CQ1 (``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` sections 3.4, 6, 7 and 13; the plan
numbers it 0083, and the coordinator renumbers it at merge if the chain has moved):

* ``faces.eyes_open`` (a boolean no writer ever filled) is dropped; ``eyes_closed`` and ``smile`` hold the 0 to 1 scores,
  ``NULL`` for a face not judged;
* ``photo_face_traits``: the counts of a photo's main faces judged, closed and smiling, with the partial indexes of the
  library filters;
* ``photo_focus_grids``: the quantised sharpness of a photo's cells;
* the analyser kinds ``face_expressions`` and ``focus_grid``, and the stack reason ``raw_pair``.

Both new tables are project tables with the forced row-level security of ``schema_0010``. The downgrade drops them and the
two scores, adds ``eyes_open`` back, reads a ``raw_pair`` stack as an edited copy, and returns the old analyser kinds
``NOT VALID`` because an analyser row is immutable.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``DROP COLUMN``, ``ADD CONSTRAINT ... NOT VALID``,
Notes on rewrites; https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX (partial indexes;
https://www.postgresql.org/docs/18/sql-createindex.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), Binary Data Types (``bytea``, ``octet_length``;
https://www.postgresql.org/docs/18/datatype-binary.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0085 import apply


revision = '0085_culling_faces_and_focus'
down_revision = '0084_photo_library_preset'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
