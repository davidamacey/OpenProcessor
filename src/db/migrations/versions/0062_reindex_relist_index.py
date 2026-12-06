"""The index that reads a space's newest relist runs without walking the table: ``ix_embedding_reindex_runs_relist``.

Revision ID: 0062_reindex_relist_index
Revises: 0061_video_start_offset

Lane c-w34fdb2. ``reindex_runs.relist_outcomes_statement`` (the back-off read of the index beat) reads, for each asked
space, its newest ``relist`` runs whose job has finished: ``ORDER BY id DESC LIMIT n`` of one space. The only index
that led with ``space_id`` was the foreign-key index, so the planner either walked the primary key backwards
(UUIDv7 ids are time ordered) and filtered the space away, reading most of the table to find a space's runs, or read
all of the space's runs and sorted them. This partial index holds the ``relist`` runs of a space in the statement's
order, so the beat reads the first few entries of each asked space's range and stops.

Built without blocking writes (``src/db/migrations/concurrent.py``). The foreign-key index stays: it serves the
cascade of a space's delete for every mode.

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently" and partial indexes, and
"Indexes and ORDER BY" (https://www.postgresql.org/docs/18/sql-createindex.html,
https://www.postgresql.org/docs/18/indexes-partial.html, https://www.postgresql.org/docs/18/indexes-ordering.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0062_reindex_relist_index'
down_revision = '0061_video_start_offset'
branch_labels = None
depends_on = None

_INDEX = 'ix_embedding_reindex_runs_relist'


def upgrade() -> None:
    build_index(
        _INDEX,
        f'CREATE INDEX CONCURRENTLY {_INDEX} ON embedding_reindex_runs '
        "(space_id, id DESC) WHERE mode = 'relist'",
    )


def downgrade() -> None:
    drop_index(_INDEX)
