"""``memory_details.event_entity_key``: the event or trip a memory is made from, as an indexed reference.

Revision ID: 0029_memory_event_key
Revises: 0028_memory_ready_claim

An event or trip memory named its event only inside JSON (``reasons->>'subject' = 'event:<key>'``), with no
index and no foreign key, so an events re-key could orphan a saved memory. The column is nullable, references
``entities`` with ``ON DELETE SET NULL`` (deleting an event never deletes the memory), and is filled from the
stored subject by the revision itself (``changes.BACKFILL``). ``ix_memory_details_event`` serves the events
job's pin and the ``SET NULL`` of a deleted event; it is built in the revision's transaction (the column is new
and ``memory_details`` is already locked by the ``ALTER TABLE``).

Official documentation read: PostgreSQL 18 ALTER TABLE
(https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX and partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html), foreign keys and ``ON DELETE SET NULL``
(https://www.postgresql.org/docs/18/ddl-constraints.html#DDL-CONSTRAINTS-FK).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0029 import changes


revision = '0029_memory_event_key'
down_revision = '0028_memory_ready_claim'
branch_labels = None
depends_on = None


def upgrade() -> None:
    for statement in changes.UP_STATEMENTS:
        op.execute(statement)
    op.execute(changes.BACKFILL)
    op.execute(changes.INDEX)


def downgrade() -> None:
    for statement in changes.DOWN_STATEMENTS:
        op.execute(statement)
