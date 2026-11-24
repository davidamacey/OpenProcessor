"""``ingest_source_files.transient_attempts``: how often a file failed for a reason that is not its own.

Revision ID: 0019k_ingest_transient_attempts
Revises: 0019j_geo_country_shapes

A transient failure (the engine or the database was busy) uses no ``attempts``, so a file that fails
transiently for ever (an engine error that every repeat gives the same photo, or an outage that
never ends) kept a bulk run waiting for it without end and was never counted as failed. The new
counter bounds that: ``src/db/repos/ingest_sources.py`` adds one per transient failure and ends the
row ``failed`` for good (attempts used up, its last transient error kept) at
``MAX_TRANSIENT_ATTEMPTS``.

``ADD COLUMN ... NOT NULL DEFAULT 0`` with a constant default is a catalog change only: PostgreSQL
stores the default in the table's metadata and does not rewrite the table or its indexes (PostgreSQL
18, ALTER TABLE, "ADD COLUMN": https://www.postgresql.org/docs/18/sql-altertable.html). It takes
``ACCESS EXCLUSIVE`` for that catalog change only; the owner role's ``lock_timeout`` (60 s,
``src/db/roles.py``) ends a wait behind a long transaction instead of queueing every reader behind
it. ``DROP COLUMN`` does not rewrite either. Alembic ``op.add_column`` / ``op.drop_column``
(https://alembic.sqlalchemy.org/en/latest/ops.html#alembic.operations.Operations.add_column). No
index: the counter is read and written on the row a statement already found by its primary key.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0019k_ingest_transient_attempts'
down_revision = '0019j_geo_country_shapes'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        'ingest_source_files',
        sa.Column('transient_attempts', sa.Integer(), server_default='0', nullable=False),
    )


def downgrade() -> None:
    op.drop_column('ingest_source_files', 'transient_attempts')
