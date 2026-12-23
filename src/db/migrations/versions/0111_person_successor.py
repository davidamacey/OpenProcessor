"""A person remembers the person a regroup gave its faces to.

Revision ID: 0111_person_successor
Revises: 0110_served_names

A full grouping run keeps the key of a person nobody acted on only while half of the faces overlap. When it does
not, the faces go to another key and the old person is left with none. Someone the library is shared with may have
linked the old person to one of their own, and nothing in the owner's library shows that. ``successor_key`` names
the person that took over, so the link is followed. The column starts empty: a regroup before this revision left
no trace.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` of a nullable column with no default does
not rewrite the table; https://www.postgresql.org/docs/18/sql-altertable.html) and Partial Indexes
(https://www.postgresql.org/docs/18/indexes-partial.html); Alembic "Operation Reference" (``add_column``,
``drop_constraint``,
``create_foreign_key``, ``create_index``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0111_person_successor'
down_revision = '0110_served_names'
branch_labels = None
depends_on = None

FOREIGN_KEY = 'fk_entities_successor_key_entities'


def upgrade() -> None:
    # a rerun (the version set back over a database already at head) leaves what is there
    op.add_column(
        'entities', sa.Column('successor_key', sa.BigInteger(), nullable=True), if_not_exists=True
    )
    op.drop_constraint(op.f(FOREIGN_KEY), 'entities', type_='foreignkey', if_exists=True)
    op.create_foreign_key(
        op.f(FOREIGN_KEY),
        'entities',
        'entities',
        ['successor_key'],
        ['entity_key'],
        ondelete='SET NULL',
    )
    op.create_index(
        'ix_entities_successor_key',
        'entities',
        ['successor_key'],
        postgresql_where=sa.text('successor_key IS NOT NULL'),
        if_not_exists=True,
    )


def downgrade() -> None:
    op.drop_column('entities', 'successor_key')
