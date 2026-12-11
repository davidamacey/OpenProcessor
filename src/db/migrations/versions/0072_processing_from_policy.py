"""The retired ingest-policy switches become stages of the processing choice; ledger rows say ``stage_off``.

Revision ID: 0072_processing_from_policy
Revises: 0071_project_processing

Plan 10 card P3. ``embedding.mode`` ``lazy`` and ``none`` and ``clustering.automatic`` said, a second time,
what the processing choice says (design finding F5), so they are retired with no shim:
``project_settings.processing`` takes their meaning and the policy loses them
(``src/db/migrations/schema_0072/apply.py`` has the rules). The ledger rows a stage left out wrote
(``text_reader`` ``text_disabled``, a photo's ``face_detector`` ``faces_disabled``) move to the one reason
``stage_off``, which the reprocess selector ``analysis_skipped`` reads.

The settings move is one UPDATE over the rows that carry a retired value (``project_settings`` has one row per
project). The ledger move touches one row per stored photo, so it runs in key ranges as the owner role, one
statement per range, and is idempotent. The downgrade moves the three switches back into the policy and the
reasons back, and deletes the ``detector`` and ``signals`` ``stage_off`` rows this revision's code wrote.

Official documentation read: PostgreSQL 18 "JSON Functions and Operators" (``jsonb_set``, the ``-`` and
``||`` operators; https://www.postgresql.org/docs/18/functions-json.html); Alembic "Operation Reference"
(``op.execute``, ``op.get_bind``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0072 import apply


revision = '0072_processing_from_policy'
down_revision = '0071_project_processing'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
