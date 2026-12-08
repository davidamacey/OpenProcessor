"""The erasure job may delete the rows of a ready partition; the index its source-file delete reads.

Revision ID: 0019b_erasure_allows
Revises: 0019a_entity_machine_name

Chapter 4, lane ER-a (coordinator ruling on the two schema gaps the erasure runner found).

1. ``cluster_children_ready_immutable`` (``schema_0002/security.py``) let a row of a ready partition be
   deleted only by the project's delete job (``op_project_delete_allows``). 15a section 8 gives the
   running erasure job of the project the same right (``op_erasure_allows``, ``schema_0010``), as the
   claim log's trigger already does: the runner deletes an erased photo's, item's, box's or face's
   ``cluster_memberships`` rows, and a ready partition holding one refused the chunk. The function is
   replaced in place (``CREATE OR REPLACE`` keeps its triggers on ``partition_clusters`` and
   ``cluster_memberships``); an UPDATE of a ready partition's row stays refused.
2. ``ix_ingest_source_files_image`` on ``ingest_source_files (source_id, image_id)``: the runner's
   delete of a chunk's source-file rows joins the project's sources and matches ``image_id`` against
   the chunk's wire ids; without it every chunk read every file row of the project's sources. The
   table has no ``project_id`` (a file belongs to its source), so the source leads. The table is
   filled and ``db-migrate`` runs while the previous ``api`` and workers still serve, so the index is
   built without blocking writes (``src/db/migrations/concurrent.py``).

Official documentation read: PostgreSQL 18 CREATE FUNCTION (``CREATE OR REPLACE``: "the ownership
and permissions of the function do not change", the triggers that name it keep using it;
https://www.postgresql.org/docs/18/sql-createfunction.html), CREATE INDEX, "Building Indexes
Concurrently" (https://www.postgresql.org/docs/18/sql-createindex.html); Alembic
``MigrationContext.autocommit_block`` (https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.concurrent import build_index, drop_index


revision = '0019b_erasure_allows'
down_revision = '0019a_entity_machine_name'
branch_labels = None
depends_on = None

_INDEX = 'ix_ingest_source_files_image'

_FUNCTION = """
CREATE OR REPLACE FUNCTION cluster_children_ready_immutable() RETURNS trigger
  LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
  DECLARE
    parent_status text;
  BEGIN
    SELECT status INTO parent_status FROM cluster_partitions WHERE id = OLD.partition_id;
    IF parent_status IS NULL OR parent_status <> 'ready'
       OR (TG_OP = 'DELETE' AND (op_project_delete_allows(OLD.project_id)@ERASURE@)) THEN
      RETURN CASE TG_OP WHEN 'DELETE' THEN OLD ELSE NEW END;
    END IF;
    RAISE EXCEPTION 'cluster_partition_immutable: % of a row of a ready partition', TG_OP
      USING ERRCODE = 'integrity_constraint_violation';
  END $$
"""
UPGRADE_FUNCTION = _FUNCTION.replace('@ERASURE@', ' OR op_erasure_allows(OLD.project_id)')
DOWNGRADE_FUNCTION = _FUNCTION.replace('@ERASURE@', '')


def upgrade() -> None:
    op.execute(UPGRADE_FUNCTION)
    build_index(
        _INDEX, f'CREATE INDEX CONCURRENTLY {_INDEX} ON ingest_source_files (source_id, image_id)'
    )


def downgrade() -> None:
    drop_index(_INDEX)
    op.execute(DOWNGRADE_FUNCTION)
