"""The plate detector and the plate reader change their stored names: ``plate_detector`` and ``plate_reader``.

Revision ID: 0075_plate_model_names
Revises: 0074_processing_from_policy

The models were called ``identity_text_detector`` and ``identity_text_reader``; the owner's decision of
11 December 2026 gives them plain names. A data revision with no DDL: every stored model name moves
(``src/db/migrations/schema_0075/changes.py`` lists them and why), and the hash of the library's plate reading
analyser is rewritten with the reader's new name inside it, so no stored plate is read again. The summary
counts of a detector move with its boxes because the application, not a trigger, writes them.
The downgrade moves each name and the hash back.

Official documentation read: PostgreSQL 18 ALTER TABLE (``DISABLE TRIGGER``,
https://www.postgresql.org/docs/18/sql-altertable.html) and INSERT (``ON CONFLICT``,
https://www.postgresql.org/docs/18/sql-insert.html); Alembic "Operation Reference" (``op.execute``,
``op.get_bind``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0075 import apply


revision = '0075_plate_model_names'
down_revision = '0074_processing_from_policy'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
