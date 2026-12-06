"""A key of its own for the idle-unload markers of Triton: ``deployment_settings`` accepts ``triton_model_residency``.

Revision ID: 0060_triton_model_residency
Revises: 0059_identity_text_count

Lane c-dep4 (the deployment profiles plan, ``docs/design/deployment_profiles_plan.md``, section 6.2). The beat tick
``op.periodic.model_idle_unload`` records, per base model that Triton holds, when a pass first saw it loaded and the
inference count of the last pass. That document has a concern of its own (it is not the GPU arbiter's), so it gets its
own key: the closed list ``ck_deployment_settings_key`` grows by ``triton_model_residency``. Nothing else changes. The
downgrade deletes that row (derived state) and puts the four old keys back.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``,
https://www.postgresql.org/docs/18/sql-altertable.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0060 import apply


revision = '0060_triton_model_residency'
down_revision = '0059_identity_text_count'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
