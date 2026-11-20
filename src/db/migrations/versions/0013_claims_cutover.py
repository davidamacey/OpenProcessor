"""The label operation is a claim set: the per-item prior table goes.

Revision ID: 0013_claims_cutover
Revises: 0012_ingest_cutover

Until now an operation kept each item's prior value in ``label_operation_members`` so an undo could
write it back. An undo now withdraws the operation's claims (15a section 3.6) and the folded state
returns on its own, so the table has no reader and no writer. The operation itself stays one row of
``label_operations`` with its JSON ``params``; no column of it changes. Dropping the table drops its
primary key, foreign key and row-level-security policy with it.

Official documentation read: PostgreSQL 18 DROP TABLE (https://www.postgresql.org/docs/18/sql-droptable.html);
Alembic ``op.drop_table`` / ``op.create_table``.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0001 import security


revision = '0013_claims_cutover'
down_revision = '0012_ingest_cutover'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_table('label_operation_members')
    # the keyset walk and the delete of one operation's opinions filter op_id and order or match item_key
    op.execute('DROP INDEX ix_class_opinions_op')
    op.execute(
        'CREATE INDEX ix_class_opinions_op ON class_opinions (op_id, item_key) WHERE op_id IS NOT NULL'
    )


def downgrade() -> None:
    op.execute('DROP INDEX ix_class_opinions_op')
    op.execute(
        'CREATE INDEX ix_class_opinions_op ON class_opinions (op_id) WHERE op_id IS NOT NULL'
    )
    op.execute(
        """
        CREATE TABLE label_operation_members (
            op_id uuid NOT NULL,
            item_id text NOT NULL,
            prior jsonb NOT NULL,
            CONSTRAINT pk_label_operation_members PRIMARY KEY (op_id, item_id),
            CONSTRAINT fk_label_operation_members_op_id_label_operations
                FOREIGN KEY (op_id) REFERENCES label_operations (id) ON DELETE CASCADE
        )
        """
    )
    column, parent, key, parent_project = security.CHILD_POLICY_TABLES['label_operation_members']
    security._enable('label_operation_members')
    security._policy(
        'label_operation_members',
        'p_label_operation_members_project',
        f'EXISTS (SELECT 1 FROM {parent} x WHERE x.{key} = label_operation_members.{column} '  # nosec B608  names from the module constants
        f'AND op_scope_allows(x.{parent_project}))',
    )
