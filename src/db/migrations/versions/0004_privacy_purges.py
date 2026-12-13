"""The counts-only record of face and text purges (replaces ``data/audit/*.jsonl``).

Revision ID: 0004_privacy_purges
Revises: 0003_near_duplicates
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from src.db.migrations.schema_0010.ddl import closed_set


COUNTS_ONLY = 'jsonb_typeof(counts) = \'object\' AND NOT jsonb_path_exists(counts, \'$.* ? (@.type() != "number" && @.type() != "boolean")\')'

# the list v0.7.0 shipped, frozen here: a released revision never reads a list later code widens
PURGE_KINDS_0004 = ('faces', 'ocr', 'photos', 'person', 'project', 'identity_text')


revision = '0004_privacy_purges'
down_revision = '0003_near_duplicates'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'privacy_purges',
        sa.Column('id', sa.Uuid(), server_default=sa.text('uuidv7()'), nullable=False),
        sa.Column('kind', sa.Text(), nullable=False),
        sa.Column(
            'at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False
        ),
        sa.Column('counts', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('actor', sa.Text(), nullable=False),
        sa.Column('host', sa.Text(), nullable=False),
        sa.CheckConstraint(
            closed_set('kind', PURGE_KINDS_0004), name=op.f('ck_privacy_purges_kind')
        ),
        sa.CheckConstraint(COUNTS_ONLY, name=op.f('ck_privacy_purges_counts_only')),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_privacy_purges')),
    )
    op.create_index('uq_privacy_purges_kind_at', 'privacy_purges', ['kind', 'at'], unique=True)


def downgrade() -> None:
    op.drop_table('privacy_purges')
