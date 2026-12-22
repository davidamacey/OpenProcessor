"""An erasure row keeps how far its erasure reaches and who asked, so a stopped job can be finished.

Revision ID: 0108_erasure_redrive
Revises: 0107_model_purpose

The files and the copies of an erased photo go after its rows. A job that stopped between the two left
them on the row; the sweep that finishes them must not reach further than the job did, so the row keeps:
``reach_copies`` (the copies in other projects go too) and ``actor_user_key`` (the person the job acted
as, filled by the database like every attribution column; NULL under the system actor). The partial
index ``ix_erasure_jobs_work_left`` holds the rows with work left. ``ix_photo_files_storage_key`` answers
whether a file is still held as a member file before it is moved into quarantine; ``photo_files`` is a
filled table, so it is built concurrently and first (``migrations/concurrent.py``): a build that fails
leaves nothing else of this revision behind.

Rows that have work left now take both values from their job. Only a photo erasure of a library by the
trash or photo subject reaches copies; an import undo, a path repair and a clip removal do not. A row
of a library's photos whose job is gone takes ``reach_copies`` NULL (not known): nothing of another project is
removed for it, and the sweep keeps the ids of its photos.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN`` with a stable default is stored
once; https://www.postgresql.org/docs/18/sql-altertable.html), partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html), UPDATE ... FROM
(https://www.postgresql.org/docs/18/sql-update.html); Alembic "Operation Reference" (``add_column``,
``create_index``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op

from src.db.migrations.concurrent import build_index, drop_index


revision = '0108_erasure_redrive'
down_revision = '0107_model_purpose'
branch_labels = None
depends_on = None

#: Written out, never imported from the live code: a released revision must keep doing what it did.
INDEX: Final = 'ix_erasure_jobs_work_left'
FILES_INDEX: Final = 'ix_photo_files_storage_key'
WORK_LEFT: Final = "state = 'running' OR cardinality(pending_files) > 0"
BACKFILL: Final = sa.text(
    """
UPDATE erasure_jobs e SET
    actor_user_key = j.requested_by_user_key,
    reach_copies = e.subject_kind = 'photo' AND p.kind = 'library' AND (
        j.kind IN ('library_trash_empty', 'library_trash_expire')
        OR (j.kind = 'library_erasure' AND coalesce(j.params ->> 'subject', '') IN ('trash', 'photo'))
    )
FROM jobs j, projects p
WHERE j.id = e.job_id AND p.id = e.project_id
  AND (e.state = 'running' OR cardinality(e.pending_files) > 0)
"""
)
UNKNOWN_REACH: Final = sa.text(
    """
UPDATE erasure_jobs e SET reach_copies = NULL
FROM projects p
WHERE p.id = e.project_id AND p.kind = 'library' AND e.subject_kind = 'photo'
  AND (e.state = 'running' OR cardinality(e.pending_files) > 0)
  AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.id = e.job_id)
"""
)


def upgrade() -> None:
    build_index(
        FILES_INDEX,
        f'CREATE INDEX CONCURRENTLY {FILES_INDEX} ON photo_files (project_id, storage_key)',
    )
    # a rerun (the version set back over a database already at head) leaves what is there
    op.add_column(
        'erasure_jobs',
        sa.Column('reach_copies', sa.Boolean(), nullable=True, server_default=sa.text('false')),
        if_not_exists=True,
    )
    op.execute(
        'ALTER TABLE erasure_jobs ADD COLUMN IF NOT EXISTS actor_user_key bigint NULL '
        'DEFAULT op_scope_user()'
    )
    op.drop_constraint(
        op.f('fk_erasure_jobs_actor_user_key_users'),
        'erasure_jobs',
        type_='foreignkey',
        if_exists=True,
    )
    op.create_foreign_key(
        op.f('fk_erasure_jobs_actor_user_key_users'),
        'erasure_jobs',
        'users',
        ['actor_user_key'],
        ['user_key'],
    )
    op.execute(BACKFILL)
    op.execute(UNKNOWN_REACH)
    op.create_index(
        INDEX,
        'erasure_jobs',
        ['project_id', 'job_id'],
        postgresql_where=sa.text(WORK_LEFT),
        if_not_exists=True,
    )


def downgrade() -> None:
    drop_index(FILES_INDEX)
    op.drop_index(INDEX, table_name='erasure_jobs')
    op.drop_column('erasure_jobs', 'actor_user_key')
    op.drop_column('erasure_jobs', 'reach_copies')
