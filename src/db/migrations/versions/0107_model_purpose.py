"""An uploaded model keeps what it is for and the digest of its file.

Revision ID: 0107_model_purpose
Revises: 0106_face_traits_stage

Plan 32 section 4.7.7. ``models.purpose`` is the sentence the person gave with ``POST /models/upload`` (at most 256
characters) and ``models.source_sha256`` the digest of the uploaded bytes. Both are NULL on the rows that exist and on
a model no upload created. Adding a nullable column is a catalog-only change in PostgreSQL 18, and the check reads a
column that holds only NULL. The downgrade drops the two columns, and the check with its column.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``ADD table_constraint``, the Notes on
rewrites; https://www.postgresql.org/docs/18/sql-altertable.html); Alembic "Operation Reference" (``add_column``,
``create_check_constraint``, ``drop_column``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0107_model_purpose'
down_revision = '0106_face_traits_stage'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # a rerun (the version set back over a database already at head) changes nothing
    op.add_column('models', sa.Column('purpose', sa.Text(), nullable=True), if_not_exists=True)
    op.add_column(
        'models', sa.Column('source_sha256', sa.Text(), nullable=True), if_not_exists=True
    )
    op.drop_constraint(op.f('ck_models_purpose'), 'models', type_='check', if_exists=True)
    # written out, never imported from the live code: a released revision keeps doing what it did
    op.create_check_constraint(op.f('ck_models_purpose'), 'models', 'char_length(purpose) <= 256')


def downgrade() -> None:
    op.drop_column('models', 'source_sha256')
    op.drop_column('models', 'purpose')
