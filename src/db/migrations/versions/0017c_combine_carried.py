"""Who decided a claim a combine carried in from its source project.

Revision ID: 0017c_combine_carried
Revises: 0017a_export_members

15c lane S7a-3. A combine copies a source's person decisions into the target as claims of actor
kind ``combine`` (15a section 3.5). A decision a person made in the source stays a person's decision
in the target: it ranks with the people and the lock rule protects it (the coordinator's ruling of
21 November). The fold reads this typed column, not a parsed ``actor`` string. ``claims.actor``
stays ``combine:<job>:<source slug>`` for the record.

``carried_actor_kind`` is NULL on every claim that carries nothing (every existing row), and
``human`` or ``import`` on a combine claim that carries a source decision. Adding a nullable
column with no default is a catalog-only change: PostgreSQL does not rewrite the table
(https://www.postgresql.org/docs/18/sql-altertable.html, "Notes"). The CHECK scans the table once
under the ACCESS EXCLUSIVE lock the same statement takes; the column is NULL everywhere, so every
row passes.

The claims table is append only: this revision changes no row.

Official documentation read: PostgreSQL 18 ALTER TABLE (ADD COLUMN, ADD CONSTRAINT) and CHECK
constraints (https://www.postgresql.org/docs/18/ddl-constraints.html).
"""

from __future__ import annotations

from alembic import op


revision = '0017c_combine_carried'
down_revision = '0017a_export_members'
branch_labels = None
depends_on = None

_CHECK = "carried_actor_kind IS NULL OR (actor_kind = 'combine' AND carried_actor_kind IN ('human', 'import'))"


def upgrade() -> None:
    op.execute('ALTER TABLE claims ADD COLUMN carried_actor_kind text NULL')
    op.execute(f'ALTER TABLE claims ADD CONSTRAINT ck_claims_carried_actor_kind CHECK ({_CHECK})')


def downgrade() -> None:
    op.execute('ALTER TABLE claims DROP CONSTRAINT ck_claims_carried_actor_kind')
    op.execute('ALTER TABLE claims DROP COLUMN carried_actor_kind')
