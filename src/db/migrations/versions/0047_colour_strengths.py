"""Colour naming v2: a photo's colours are rows with a strength, not an array.

Revision ID: 0047_colour_strengths
Revises: 0046_phone_marks_photo_content

Lane c9-colour3 (chapter 9, ``docs/design/colour_naming_v2_plan.md`` section 5). The same changes on a fresh
database and on an install at ``0046_phone_marks_photo_content``:

* the table ``photo_colours`` (``schema_0047/tables.py``): up to three rows per photo, the colour (a palette
  index) and its strength, with ``project_id`` and the forced row-level-security policy of ``schema_0010``;
  ``ix_photo_colours_strength (project_id, colour, strength DESC, photo_key DESC)`` serves the colour filter
  (``colour = ANY(...)`` of one project) and, read in order, the list of one colour by strength;
* ``photo_signals.colours`` (the array), its GIN index and the definer function ``op_photos_with_colours`` are
  dropped, and ``photo_signals.colours_read`` says the signals branch counted colours under the current rule
  (``schema_0047/changes.py``). Every existing row is ``colours_read = false`` and has no ``photo_colours`` row:
  the colours the old rule stored are not kept and not mixed with the new rule's; a re-ingest reads them again.

The downgrade drops ``photo_colours`` and puts the array, its index and the function back; the array is ``NULL``
(not counted) in every row, the colours are not written back.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` with a constant default,
``DROP COLUMN``, https://www.postgresql.org/docs/18/sql-altertable.html), multicolumn and descending indexes
(https://www.postgresql.org/docs/18/indexes-ordering.html), partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0047 import apply


revision = '0047_colour_strengths'
down_revision = '0046_phone_marks_photo_content'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
