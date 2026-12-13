"""The config kind ``export_template``: the closed list of ``config_documents.kind`` gains it.

Revision ID: 0090_export_template_kind
Revises: 0089_expressions_stage

Plan 17 card CQ4 (``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` sections 9 and 13; the plan numbers it
0086, and the coordinator renumbers it at merge if the chain has moved). An export template is a revisioned document
of the library (creator, rights, credit, usage terms) that every exported file carries; its kind is a member of the
closed list ``ck_config_documents_kind``, so the check is made again with the kind in it. No table, no column and no
data change.

The downgrade returns the old list ``NOT VALID``: a template a person saved is not deleted, and the old check holds for
every row written since.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``;
https://www.postgresql.org/docs/18/sql-altertable.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0090 import apply


revision = '0090_export_template_kind'
down_revision = '0089_expressions_stage'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
