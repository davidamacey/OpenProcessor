"""Drop the table and the ten columns that no code reads or writes.

Revision ID: 0098_drop_unused_schema
Revises: 0097_live_keys_active_jobs

``upgrade_runs`` held the steps of the upgrade from 0.6.0, a path deleted before 0.7.0 shipped. The columns were
planned for features that were built another way or not at all: ``model_engines`` ``engine_sha256``, ``cuda_graphs``,
``parity_ref``, ``parity_report_key``, ``engine_storage_key``, ``build_job_id`` (engines are built by the export job
and described by the repository manifest); ``gpu_devices.cuda_index``; ``cluster_partitions.peak_vram_mb``;
``near_dup_runs.summaries_named_at``; ``claims.subject_key_hint``. No module outside the migrations names any of them
(plan 24 card Q6, ``tests/storage/test_table_use_offline.py``). The list and the statements:
``src/db/migrations/schema_0098/changes.py``.

``DROP TABLE`` takes the table's index, checks and key with it; nothing references the table, so the default
``RESTRICT`` holds. ``DROP COLUMN`` takes the foreign key and the partial index of ``build_job_id`` with it and only
marks the column dropped in the catalogue (no table rewrite). Every statement is ``IF EXISTS`` for the installed
catch-up. The downgrade adds the columns back empty and recreates the table as revision 0001 did.

Official documentation read: PostgreSQL 18 DROP TABLE (https://www.postgresql.org/docs/18/sql-droptable.html),
ALTER TABLE (``DROP COLUMN [ IF EXISTS ]``, indexes and table constraints involving the column dropped with it, the
space reclaimed later; https://www.postgresql.org/docs/18/sql-altertable.html); Alembic "Operation Reference"
(``op.drop_table`` with ``if_exists``, ``op.execute``;
https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0098 import apply


revision = '0098_drop_unused_schema'
down_revision = '0097_live_keys_active_jobs'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
