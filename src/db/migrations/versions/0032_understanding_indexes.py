"""Understanding indexes: the two indexes chapter 10's certain lanes read through.

Revision ID: 0032_understanding_indexes
Revises: 0031_library_completeness

Chapter 10, lane B10a. Two partial indexes, no table and no column. Both sit on tables a library already fills
(``photo_capture``, ``jobs``), so each is built with ``CREATE INDEX CONCURRENTLY`` in its own autocommit block
(``src/db/migrations/concurrent.py``, the pattern of ``0020_library_advanced``): no lock that blocks writes,
and a failed build leaves nothing but a valid index, so the revision can be run again.

``ix_photo_capture_camera`` on ``photo_capture (project_id, camera_make, camera_model) WHERE camera_model IS
NOT NULL`` serves L-Q1's U4, the distinct (make, model) pairs of one library, read by a loose index scan (a
recursive CTE that jumps from pair to pair, https://wiki.postgresql.org/wiki/Loose_indexscan) as an index-only
scan: ``WHERE project_id = :p AND camera_model IS NOT NULL`` implies the predicate, so the planner may use it
(https://www.postgresql.org/docs/18/indexes-partial.html,
https://www.postgresql.org/docs/18/indexes-index-only-scans.html).

``ix_jobs_result_age`` on ``jobs (kind, finished_at) WHERE result IS NOT NULL`` serves L-J2's
``clear_short_lived_results``, deployment-wide: ``kind = ANY(:kinds) AND status = ANY(:terminal) AND
finished_at < now() - :age AND result IS NOT NULL``. ``ix_jobs_project_recent`` leads with ``project_id`` and
cannot serve it; the predicate holds no kind list, so a kind added later needs no new migration.

The downgrade drops both, concurrently.

Official documentation read: PostgreSQL 18 CREATE INDEX (building indexes concurrently,
https://www.postgresql.org/docs/18/sql-createindex.html), partial indexes and index-only scans (linked above);
Alembic autocommit_block
(https://alembic.sqlalchemy.org/en/latest/api/runtime.html#alembic.runtime.migration.MigrationContext.autocommit_block).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0032_understanding_indexes'
down_revision = '0031_library_completeness'
branch_labels = None
depends_on = None

INDEXES: tuple[tuple[str, str], ...] = (
    # L-Q1, statement U4: the distinct (camera_make, camera_model) pairs of one library (loose index scan)
    (
        'ix_photo_capture_camera',
        (
            'CREATE INDEX CONCURRENTLY ix_photo_capture_camera ON photo_capture '
            '(project_id, camera_make, camera_model) WHERE camera_model IS NOT NULL'
        ),
    ),
    # L-J2, clear_short_lived_results: kind = ANY(:kinds) AND status = ANY(:terminal)
    # AND finished_at < now() - :age AND result IS NOT NULL, deployment-wide
    (
        'ix_jobs_result_age',
        (
            'CREATE INDEX CONCURRENTLY ix_jobs_result_age ON jobs (kind, finished_at) '
            'WHERE result IS NOT NULL'
        ),
    ),
)


def upgrade() -> None:
    for name, create in INDEXES:
        build_index(name, create)


def downgrade() -> None:
    for name, _ in reversed(INDEXES):
        drop_index(name)
