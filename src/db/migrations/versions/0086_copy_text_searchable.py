"""The word search reads every text of a photo, with no plate argument; the affected documents are made again.

Revision ID: 0086_copy_text_searchable
Revises: 0085_culling_faces_and_focus

Plan 15b (owner decision of 12 December 2026): copy text is whole-photo text, always stored and always searchable;
plate settings govern only the plate feature and the display. This undoes the plate-aware word search of revisions
``0067_plate_search_weight`` (weight ``C``, ``op_photos_matching(query, plates)``, ``op_search_query``,
``op_search_doc``) and ``0068_plate_line_search`` (a line on a stored box left out of the document): the
one-argument ``op_photos_matching(tsquery)`` is back and the documents that held a reading on a box or a copy-text
line on a box are made again as one unweighted document, in the same transaction. Details and the grounds are in
``src/db/migrations/schema_0086/apply.py``. The downgrade restores the function steps of 0067 and leaves the
documents as they are.

Official documentation read: PostgreSQL 18 Text Search Types, Controlling Text Search, CREATE FUNCTION
(https://www.postgresql.org/docs/18/textsearch.html, https://www.postgresql.org/docs/18/sql-createfunction.html);
Alembic "Operation Reference" (https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0086 import apply


revision = '0086_copy_text_searchable'
down_revision = '0085_culling_faces_and_focus'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
