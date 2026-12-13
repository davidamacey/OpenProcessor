"""The identity text feature is plate text in the database: one table, three closed lists, the ledger, the jobs.

Revision ID: 0076_plate_text_names
Revises: 0075_plate_model_names

The owner's decision of 11 December 2026 gives the feature its plain name. ``identity_text_policies`` becomes
``plate_text_policies`` (constraints, trigger and policy with it); the closed lists of ``analysers.kind``,
``privacy_purges.kind`` and ``erasure_jobs.subject_kind`` and their rows move; the analyser kinds
``identity_text_boxes`` and ``identity_text_read`` become ``plate_boxes`` and ``plate_read`` with the ledger rows
that name them (so nothing is searched or read again); the job kinds, the ``include_identity_text`` key of the
export jobs and the profile keys move. ``src/db/migrations/schema_0076/changes.py`` lists every name and what
is left as written. The downgrade moves them all back.

Official documentation read: PostgreSQL 18 ALTER TABLE (``RENAME``, ``RENAME CONSTRAINT``, ``ADD CONSTRAINT ...
NOT VALID``, ``VALIDATE CONSTRAINT``; https://www.postgresql.org/docs/18/sql-altertable.html), ALTER POLICY
(https://www.postgresql.org/docs/18/sql-alterpolicy.html), ALTER TRIGGER
(https://www.postgresql.org/docs/18/sql-altertrigger.html), JSON functions (``-``, ``||``, ``?``,
``jsonb_build_object``; https://www.postgresql.org/docs/18/functions-json.html); Alembic "Operation Reference"
(``op.execute``, ``op.get_bind``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0076 import apply


revision = '0076_plate_text_names'
down_revision = '0075_plate_model_names'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
