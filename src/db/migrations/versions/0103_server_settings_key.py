"""Server settings: ``deployment_settings`` accepts ``server_settings`` and the audit log ``server_settings_changed``.

Revision ID: 0103_server_settings_key
Revises: 0101_drop_registry_migrated

Plan 25 card E2. The administrator's deployment-wide settings (sign-in, email, phones, videos, exports) are one
``deployment_settings`` row, key ``server_settings`` (:mod:`src.services.server_settings`), written whole with an
expected revision. The closed list ``ck_deployment_settings_key`` never named that key, so the database would refuse
the row; the list grows by ``server_settings``. Each write adds a line to the audit log naming the section, so
``ck_audit_events_kind`` grows by ``server_settings_changed``. Nothing else changes. The downgrade deletes the settings
row and puts both lists back (the audit list ``NOT VALID``, because the log is append only).

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``,
https://www.postgresql.org/docs/18/sql-altertable.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0103 import apply


revision = '0103_server_settings_key'
down_revision = '0101_drop_registry_migrated'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
