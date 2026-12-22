"""Revision 0108_erasure_redrive with no database: two columns, one foreign key, one partial index and the
backfill of the rows with work left; the downgrade removes them.

The expectations are written out in ``tests/db/_erasure_redrive_plan.py``, never read from the revision. That the
backfill gives only a library's trash and photo erasures a reach over copies is
``tests/db/test_erasure_redrive_migration.py`` (``-m db``, pending the wave run).
"""

from __future__ import annotations

import importlib
import io

import _erasure_redrive_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base


MODULE = 'src.db.migrations.versions.0108_erasure_redrive'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_0107() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0108_erasure_redrive'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0107_model_purpose'


def test_the_upgrade_adds_the_columns_the_index_and_fills_the_rows_with_work_left() -> None:
    up = _render('upgrade')
    assert (
        'ALTER TABLE erasure_jobs ADD COLUMN IF NOT EXISTS reach_copies BOOLEAN DEFAULT false;'
        in up
    )
    assert 'SET reach_copies = NULL' in up
    assert 'NOT EXISTS (SELECT 1 FROM jobs j WHERE j.id = e.job_id)' in up
    assert (
        'ALTER TABLE erasure_jobs ADD COLUMN IF NOT EXISTS actor_user_key bigint NULL '
        'DEFAULT op_scope_user()' in up
    )
    assert 'fk_erasure_jobs_actor_user_key_users' in up
    assert (
        'CREATE INDEX IF NOT EXISTS ix_erasure_jobs_work_left ON erasure_jobs (project_id, job_id) '
        "WHERE state = 'running' OR cardinality(pending_files) > 0" in up
    )
    assert "p.kind = 'library'" in up
    built = 'CREATE INDEX CONCURRENTLY ix_photo_files_storage_key ON photo_files (project_id, storage_key)'
    assert built in up
    assert up.index(built) < up.index('ADD COLUMN IF NOT EXISTS reach_copies'), (
        'a failed build leaves nothing else'
    )
    assert up.index('UPDATE erasure_jobs') > up.index('ADD COLUMN IF NOT EXISTS actor_user_key')


def test_the_downgrade_drops_the_index_and_the_columns() -> None:
    down = _render('downgrade')
    assert 'DROP INDEX ix_erasure_jobs_work_left' in down
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_photo_files_storage_key' in down
    for column in plan.ADDED_COLUMNS['erasure_jobs']:
        assert f'ALTER TABLE erasure_jobs DROP COLUMN {column}' in down


def test_the_model_holds_the_plan() -> None:
    table = Base.metadata.tables['erasure_jobs']
    assert tuple(c.name for c in table.columns)[-2:] == plan.ADDED_COLUMNS['erasure_jobs']
    assert {i.name for i in table.indexes} >= plan.PARTIAL_INDEXES
    files = Base.metadata.tables['photo_files']
    assert {i.name for i in files.indexes} >= plan.PLAIN_INDEXES
