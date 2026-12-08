"""The index that pages a source's failed files without reading the source's whole range.

Revision ID: 0050_ingest_source_errors_index
Revises: 0049_library_scan_queue

Lane c-ixerr. ``errors_statement`` (``src/db/repos/ingest_sources.py``, the failed-files page of
``GET /ingest/sources/{id}/errors``) reads ``WHERE source_id = :s AND status = 'failed'`` ordered by
``updated_at DESC, file_key`` with a keyset on that pair. Only ``status = 'failed'`` is filtered (a dead
file is a failed row at the attempt cap, split off in Python). The primary key leads with ``source_id``,
so the planner read the source's whole key range, filtered the status and sorted: costly for a source with
millions of files. This partial index holds just the failed rows in the statement's order, so a page is a
bounded index range scan.

Built without blocking writes (``src/db/migrations/concurrent.py``).

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently" and partial
indexes (https://www.postgresql.org/docs/18/sql-createindex.html,
https://www.postgresql.org/docs/18/indexes-partial.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0050_ingest_source_errors_index'
down_revision = '0049_library_scan_queue'
branch_labels = None
depends_on = None

_INDEX = 'ix_ingest_source_files_failed'


def upgrade() -> None:
    build_index(
        _INDEX,
        f'CREATE INDEX CONCURRENTLY {_INDEX} ON ingest_source_files '
        "(source_id, updated_at DESC, file_key) WHERE status = 'failed'",
    )


def downgrade() -> None:
    drop_index(_INDEX)
