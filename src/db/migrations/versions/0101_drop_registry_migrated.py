"""Drop the two unused columns of class registries left from the 0.6 upgrade.

Revision ID: 0101_drop_registry_migrated
Revises: 0100_calendar_described

``class_registries.migrated_from`` and ``migrated_at`` were written only by the 0.6.0 upgrade loader, which is deleted
(upgrades come from 0.7.0); nothing reads them. The check constraint on ``migrated_from`` goes with the column.

Official documentation read: Alembic operations ``drop_constraint`` and ``drop_column``
(https://alembic.sqlalchemy.org/en/latest/ops.html) and PostgreSQL 18 ALTER TABLE (https://www.postgresql.org/docs/18/sql-altertable.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0101_drop_registry_migrated'
down_revision = '0100_calendar_described'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint(op.f('ck_class_registries_migrated_from'), 'class_registries', type_='check')
    op.drop_column('class_registries', 'migrated_at')
    op.drop_column('class_registries', 'migrated_from')


def downgrade() -> None:
    op.add_column('class_registries', sa.Column('migrated_from', sa.Text(), nullable=True))
    op.add_column(
        'class_registries', sa.Column('migrated_at', sa.DateTime(timezone=True), nullable=True)
    )
    op.create_check_constraint(
        op.f('ck_class_registries_migrated_from'),
        'class_registries',
        "migrated_from = 'class_registry_file'",
    )
