"""Plate text in the word search is a weight, so a library that turns plate reading off stops finding it at once.

Revision ID: 0067_plate_search_weight
Revises: 0066_config_person_keys

Lane c-ceilsearch (chapter 18, G-15). A library whose effective plate-reading mode is ``off`` (its policy row, or the
deployment ceiling ``OP_IDENTITY_TEXT_MAX_MODE``) but that holds readings stored in an earlier ``raw`` period still
had them in ``photo_search.doc``, so its typed word search found a photo by its plate while every plate route refused.
The text read on objects is now stored in the document under the tsvector weight ``C`` and the query side leaves that
weight out while plate text is hidden: ``op_photos_matching(query, plates)`` (the definer read of 0024 with a second
argument), ``op_search_query`` (the query restricted to the other weights) and ``op_search_doc`` (the document for a
rank). One document and one GIN index serve both modes; nothing is rebuilt when a mode changes. The documents that
hold plate text are made again with the weight by this revision. Details and the grounds are in
``src/db/migrations/schema_0067/apply.py``.

Official documentation read: PostgreSQL 18 Text Search Types, Text Search Functions and Operators, GIN Extensibility,
CREATE FUNCTION (https://www.postgresql.org/docs/18/textsearch.html,
https://www.postgresql.org/docs/18/sql-createfunction.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0067 import apply


revision = '0067_plate_search_weight'
down_revision = '0066_config_person_keys'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
