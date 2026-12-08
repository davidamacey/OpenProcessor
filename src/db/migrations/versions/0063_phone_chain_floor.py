"""Where a device's chain of acks began: ``phone_sync_checkpoints.chain_floor``.

Revision ID: 0063_phone_chain_floor
Revises: 0062_reindex_relist_index

Lane c-pruneck (gate row "Feed conformance", bar ``feed_pruned_checkpoint_reset_once``). A device reset by the
prune starts from nothing, and its first page acks a row whose transaction is older than the library's floor. The
checkpoint was stored as given, and the ack statement never moves a checkpoint below the floor (a stream that was
running when a prune batch committed must not hide a gap), so the new checkpoint stayed below the floor for good and
every later stream was a reset again. The column keeps the floor the chain began under (``0`` before any prune):
a checkpoint below the floor is reset, or refused a move, only when its chain began under a lower floor, since a device
that began at the floor missed no tombstone that was pruned before it began.

``NOT NULL DEFAULT '0'::xid8`` is a constant default: PostgreSQL stores it in the catalogue and rewrites nothing
(PostgreSQL 18 ALTER TABLE, "Adding a column with a constant default"). Existing checkpoints get ``0``, which is the old
rule exactly. No index, grant or policy changes: the column is read with the row by its primary key. The downgrade drops
the column.

Official documentation read: PostgreSQL 18 ALTER TABLE (https://www.postgresql.org/docs/18/sql-altertable.html);
INSERT, ``ON CONFLICT DO UPDATE`` and the ``excluded`` table (https://www.postgresql.org/docs/18/sql-insert.html);
Immich Sync v2 (https://immich.app/blog/sync-v2) for the checkpoint-and-reset design.
"""

from __future__ import annotations

from alembic import op


revision = '0063_phone_chain_floor'
down_revision = '0062_reindex_relist_index'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE phone_sync_checkpoints ADD COLUMN IF NOT EXISTS chain_floor xid8 NOT NULL DEFAULT '0'::xid8"
    )


def downgrade() -> None:
    op.execute('ALTER TABLE phone_sync_checkpoints DROP COLUMN chain_floor')
