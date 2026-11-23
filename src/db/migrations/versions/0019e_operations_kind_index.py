"""The index that counts a project's library operations without reading its labelling ones.

Revision ID: 0019e_operations_kind_index
Revises: 0019d_album_position_index

Chapter 4 stage 2, fix lane FX-G5. ``label_operations`` holds the operations of labelling and of the
gallery side by side. The Activity screen's count is ``project_id = :p AND kind = ANY(<library kinds>)``;
``ix_label_operations_recent`` leads with ``project_id`` and then ``created_at``, so the count read every
operation of the project and filtered the kind off the table, labelling batches included. Leading with
``(project_id, kind)`` lets the count answer from the index alone: one range per library kind, the
retention caps (6,000 operations) bound the entries read, and no table page is touched once the table is
vacuumed.

Built without blocking writes (``src/db/migrations/concurrent.py``).

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html) and index-only scans
(https://www.postgresql.org/docs/18/indexes-index-only-scans.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0019e_operations_kind_index'
down_revision = '0019d_album_position_index'
branch_labels = None
depends_on = None

_INDEX = 'ix_label_operations_project_kind'


def upgrade() -> None:
    build_index(
        _INDEX,
        f'CREATE INDEX CONCURRENTLY {_INDEX} ON label_operations (project_id, kind)',
    )


def downgrade() -> None:
    drop_index(_INDEX)
