"""Drop the two unused columns of class registries left from the 0.6 upgrade.

Revision ID: 0101_drop_registry_migrated
Revises: 0100_calendar_described

``class_registries.migrated_from`` and ``migrated_at`` were written only by the 0.6.0 upgrade loader, which is deleted
(upgrades come from 0.7.0); nothing reads them. The check constraint on ``migrated_from`` goes with the column.

The upgrade is ``IF EXISTS`` throughout: a failed upgrade is run again, and the installed catch-up runs every revision
over a database that already has the later shape, where the constraint and both columns are gone (the same rule as
0098 and 0099). Alembic's ``drop_constraint`` and ``drop_column`` have no ``if_exists`` option for a column or a
constraint, so the statements go through ``op.execute``.

Official documentation read: Alembic operations ``execute``, ``add_column`` and ``create_check_constraint``
(https://alembic.sqlalchemy.org/en/latest/ops.html) and PostgreSQL 18 ALTER TABLE (``DROP CONSTRAINT [ IF EXISTS ]``,
``DROP COLUMN [ IF EXISTS ]``; https://www.postgresql.org/docs/18/sql-altertable.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0101_drop_registry_migrated'
down_revision = '0100_calendar_described'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        'ALTER TABLE class_registries DROP CONSTRAINT IF EXISTS ck_class_registries_migrated_from'
    )
    op.execute('ALTER TABLE class_registries DROP COLUMN IF EXISTS migrated_at')
    op.execute('ALTER TABLE class_registries DROP COLUMN IF EXISTS migrated_from')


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
