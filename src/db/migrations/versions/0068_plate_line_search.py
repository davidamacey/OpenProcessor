"""A copy-text line on a plate box no longer feeds the word search; the documents that hold one are made again.

Revision ID: 0068_plate_line_search
Revises: 0067_plate_search_weight

Lane c-ceilsearch2 (chapter 18, G-15; the plate-reading plan, section 2.5). With plate reading off,
the typed word search still found 28 of 31 photos by their plate: 27 of them had the plate characters in the
whole-photo OCR text, which is ordinary document text. The document statement now leaves out a whole-photo line
that lies on a stored box (``src.db.repos.line_on_box``, the rule of the purge's S5 step); the plate text reaches
the search through the box reading under weight C, which the query leaves out while plate reading is off. This
revision makes the documents of the photos that have such a line again (``src/db/migrations/schema_0068/apply.py``).
There is no schema change, so there is nothing to undo: the downgrade is empty, and the documents the old
statement would make again hold the lines the next refresh drops.

Official documentation read: PostgreSQL 18 "Text Search Types" and "Controlling Text Search"
(https://www.postgresql.org/docs/18/textsearch-controls.html), INSERT ... ON CONFLICT
(https://www.postgresql.org/docs/18/sql-insert.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0068 import apply


revision = '0068_plate_line_search'
down_revision = '0067_plate_search_weight'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    """A data rebuild: the documents stay as they are, and the schema is untouched."""
