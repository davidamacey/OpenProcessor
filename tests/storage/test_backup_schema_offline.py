"""Revision 0034_library_backup rendered to SQL with no database, against the plan of chapter 11.

The expectations are written here from chapter 11 INTERFACE section 3 (and the 30 November change note on
``verify_every_days``), never read from the migration. What only a server answers (that the SQL runs, that a
bad row is refused, that the models equal the database) is in ``tests/db/test_backup_schema.py`` (pending the
wave run).
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path
from typing import get_args

import pytest
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.config.queue import QUEUE_PROFILE, TaskQueues
from src.db.base import Base
from src.db.migrations.schema_0034 import changes
from src.db.models.backup import CREDENTIALS_IN_REPOSITORY
from src.db.models.library_complete import IMPORT_SOURCE_KINDS
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE
from src.schemas.curation import backup as wire
from src.schemas.curation.library_tidy import ImportSource


MODULE = 'src.db.migrations.versions.0034_library_backup'
PROBE_QUEUE_MODULE = 'src.db.migrations.versions.0033_probe_queue'
VERSIONS = Path('src/db/migrations/versions')

TARGET_COLUMNS = (
    'target_key', 'target_id', 'name', 'kind', 'repository', 'enabled', 'time_zone', 'schedule_hour',
    'every_hours', 'keep_daily', 'keep_weekly', 'keep_monthly', 'include_originals',
    'include_state_files', 'include_promoted_models', 'include_install_files', 'include_sources',
    'verify_every_days', 'check_next_group', 'check_groups', 'created_at', 'updated_at',
)  # fmt: skip
RUN_COLUMNS = (
    'run_key', 'run_id', 'target_key', 'job_id', 'kind', 'status', 'started_at', 'finished_at',
    'db_snapshot', 'files_snapshots', 'schema_revision', 'manifest', 'bytes_added', 'error_code',
    'verified_at', 'verify', 'forgotten_at', 'detail',
)  # fmt: skip
DEFAULTS = {
    'enabled': 'true', 'time_zone': "'UTC'", 'schedule_hour': '3', 'every_hours': '24',
    'keep_daily': '14', 'keep_weekly': '8', 'keep_monthly': '12', 'include_originals': 'false',
    'include_state_files': 'true', 'include_promoted_models': 'true', 'include_install_files': 'false',
    'include_sources': "'{}'", 'verify_every_days': '7', 'check_next_group': '1',
    'check_groups': '28', 'target_id': 'gen_random_uuid()',
}  # fmt: skip
OLD_QUEUES = (
    'jobs', 'interactive', 'periodic', 'arbiter', 'open_vocab', 'autolabel', 'assist_loop',
    'gpu_train', 'gpu_export', 'gpu_eval', 'cluster', 'library', 'media_remux', 'media_transcode',
    'media_render', 'gpu_probe',
)  # fmt: skip


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def _list(sql: str, table: str, name: str) -> tuple[str, ...]:
    found = re.search(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\)', sql
    )
    assert found, name
    return tuple(re.findall(r"'([^']*)'", found.group(1)))


def test_the_revision_chains_on_the_head_it_was_written_against_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0034_library_backup'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert module.down_revision == '0033_probe_queue'
    assert code_head() == '0039_phone_sync'
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_both_tables_are_created_in_order_with_the_planned_columns() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == ['backup_targets', 'backup_runs']
    assert create_table_columns(created['backup_targets']) == list(TARGET_COLUMNS)
    assert create_table_columns(created['backup_runs']) == list(RUN_COLUMNS)


def test_the_models_have_the_same_columns_in_the_same_order() -> None:
    assert [c.name for c in Base.metadata.tables['backup_targets'].columns] == list(TARGET_COLUMNS)
    assert [c.name for c in Base.metadata.tables['backup_runs'].columns] == list(RUN_COLUMNS)


def test_the_target_defaults_are_the_planned_ones() -> None:
    created = create_tables(upgrade_sql())['backup_targets']
    for column, default in DEFAULTS.items():
        assert re.search(rf'^\s+{column} [^\n]*DEFAULT {re.escape(default)},?$', created, re.M), (
            column
        )


def test_the_keys_and_the_wire_ids_are_the_planned_ones() -> None:
    created = create_tables(upgrade_sql())
    assert 'target_key bigint GENERATED ALWAYS AS IDENTITY' in created['backup_targets']
    assert 'PRIMARY KEY (target_key)' in created['backup_targets']
    assert 'UNIQUE (target_id)' in created['backup_targets']
    assert 'UNIQUE (name)' in created['backup_targets']
    assert 'run_key bigint GENERATED ALWAYS AS IDENTITY' in created['backup_runs']
    assert 'PRIMARY KEY (run_key)' in created['backup_runs']
    assert 'UNIQUE (run_id)' in created['backup_runs']
    assert 'run_id uuid NOT NULL,' in created['backup_runs']


def test_the_target_bounds_are_the_planned_ones() -> None:
    created = create_tables(upgrade_sql())['backup_targets']
    for column, low, high in (
        ('schedule_hour', 0, 23),
        ('every_hours', 1, 168),
        ('keep_daily', 0, 1000),
        ('keep_weekly', 0, 1000),
        ('keep_monthly', 0, 1000),
        ('verify_every_days', 1, 365),
    ):
        assert f'CHECK ({column} BETWEEN {low} AND {high})' in created, column
    assert "CHECK (name ~ '^[a-z0-9][a-z0-9_-]{0,31}$')" in created
    assert "CHECK (kind IN ('local', 's3', 'rest'))" in created
    assert 'check_groups >= 1 AND check_next_group BETWEEN 1 AND check_groups' in created


def test_the_run_lists_are_the_planned_ones() -> None:
    created = create_tables(upgrade_sql())['backup_runs']
    kinds = "CHECK (kind IN ('backup', 'verify', 'prune', 'restore', 'restore_undo', 'restore_discard'))"
    assert kinds in created
    assert "CHECK (status IN ('running', 'succeeded', 'failed', 'partial'))" in created


def test_the_run_foreign_keys_cascade_with_the_target_and_null_with_the_job() -> None:
    created = create_tables(upgrade_sql())['backup_runs']
    assert (
        'FOREIGN KEY (target_key) REFERENCES backup_targets(target_key) ON DELETE CASCADE'
        in created
    )
    assert 'FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE SET NULL' in created
    assert 'job_id uuid NULL,' in created


def test_the_indexes_are_exactly_the_planned_ones() -> None:
    found = {
        m.group(1): m.group(0)
        for m in re.finditer(r'CREATE (?:UNIQUE )?INDEX (\w+) [^;]*', upgrade_sql())
    }
    assert set(found) == {
        'ix_backup_runs_target',
        'ix_backup_runs_points',
        'ix_backup_runs_verified',
        'uq_backup_runs_snapshot',
        'ix_backup_runs_job_id',
    }
    assert 'ON backup_runs (target_key, run_key DESC)' in found['ix_backup_runs_target']
    assert 'WHERE' not in found['ix_backup_runs_target']
    assert found['ix_backup_runs_points'].endswith(
        "(target_key, run_key DESC) WHERE kind = 'backup' AND status IN ('succeeded', 'partial') "
        'AND forgotten_at IS NULL'
    )
    assert found['ix_backup_runs_verified'].endswith(
        '(target_key, verified_at DESC) WHERE verified_at IS NOT NULL'
    )
    assert found['uq_backup_runs_snapshot'].startswith('CREATE UNIQUE INDEX')
    assert found['uq_backup_runs_snapshot'].endswith(
        '(target_key, db_snapshot) WHERE db_snapshot IS NOT NULL'
    )
    assert 'CONCURRENTLY' not in upgrade_sql()  # the tables are new


def test_the_models_carry_the_same_indexes() -> None:
    names = {i.name for i in Base.metadata.tables['backup_runs'].indexes}
    assert names == {
        'ix_backup_runs_target',
        'ix_backup_runs_points',
        'ix_backup_runs_verified',
        'uq_backup_runs_snapshot',
        'ix_backup_runs_job_id',
    }


@pytest.mark.parametrize('table', ['backup_targets', 'backup_runs'])
def test_a_deployment_wide_table_has_no_project_and_no_policy(table: str) -> None:
    sql = upgrade_sql()
    assert 'project_id' not in create_tables(sql)[table]
    assert 'ROW LEVEL SECURITY' not in sql
    assert 'CREATE POLICY' not in sql
    assert 'project_id' not in {c.name for c in Base.metadata.tables[table].columns}


def test_the_queue_list_gains_backup_and_nothing_else_and_is_what_the_build_declared_then() -> None:
    sql = upgrade_sql()
    assert _list(sql, 'queue_controls', 'ck_queue_controls_queue') == (*OLD_QUEUES, 'backup')
    # a later revision appends its own queue (0037 ``media_analyse``)
    assert TaskQueues.ALL[: len(changes.QUEUE_NAMES_0034)] == changes.QUEUE_NAMES_0034
    assert changes.QUEUE_NAMES_0033 == importlib.import_module(PROBE_QUEUE_MODULE).QUEUE_NAMES_0033
    assert TaskQueues.BACKUP == 'backup'
    assert QUEUE_PROFILE[TaskQueues.BACKUP] == 'core'


def test_the_import_source_list_gains_apple_photos_and_the_wire_and_the_model_agree() -> None:
    sql = upgrade_sql()
    assert _list(sql, 'library_import_items', 'ck_library_import_items_source_kind') == (
        'takeout',
        'immich',
        'apple_photos',
    )
    assert changes.IMPORT_SOURCE_KINDS_0034 == ('takeout', 'immich', 'apple_photos')
    assert IMPORT_SOURCE_KINDS[:3] == changes.IMPORT_SOURCE_KINDS_0034  # 0039 appends ``phone``
    assert get_args(ImportSource) == IMPORT_SOURCE_KINDS


def test_the_downgrade_drops_the_tables_and_restores_the_old_lists() -> None:
    sql = downgrade_sql()
    assert sql.index('DROP TABLE backup_runs') < sql.index('DROP TABLE backup_targets')
    assert "DELETE FROM queue_controls WHERE queue = 'backup'" in sql
    assert sql.index('DELETE FROM queue_controls') < sql.index(
        'ADD CONSTRAINT ck_queue_controls_queue'
    )
    assert _list(sql, 'queue_controls', 'ck_queue_controls_queue') == OLD_QUEUES
    queue = re.search(r'ADD CONSTRAINT ck_queue_controls_queue[^;]*;', sql)
    assert queue
    assert 'NOT VALID' not in queue.group(0), (
        'no pause row of the new queue is left, so the check is valid'
    )
    source = re.search(r'ADD CONSTRAINT ck_library_import_items_source_kind[^;]*;', sql)
    assert source
    assert source.group(0).endswith('NOT VALID;'), 'an imported item of the new source stays'
    assert _list(sql, 'library_import_items', 'ck_library_import_items_source_kind') == (
        'takeout',
        'immich',
    )


def test_the_closed_lists_equal_the_wire_literals() -> None:
    from src.db.models import backup as model

    assert get_args(wire.BackupTargetKind) == model.BACKUP_TARGET_KINDS
    assert get_args(wire.BackupRunKind) == model.BACKUP_RUN_KINDS
    assert get_args(wire.BackupRunStatus) == model.BACKUP_RUN_STATUSES


@pytest.mark.parametrize(
    ('repository', 'refused'),
    [
        ('/backup/local/repository', False),
        ('/srv/me@home/repo', False),
        ('rest:https://backup.example.net:8000/library', False),
        ('rest:http://10.0.0.5:8000/', False),
        ('s3:https://s3.example.net/bucket/path', False),
        ('s3:s3.amazonaws.com/bucket', False),
        ('rest:https://user:secret@backup.example.net:8000/library', True),
        ('rest:https://user@backup.example.net/library', True),
        ('s3:https://key:secret@s3.example.net/bucket', True),
        ('s3:key@s3.example.net/bucket', True),
    ],
)
def test_the_credential_check_refuses_user_information_in_a_url_authority(
    repository: str, refused: bool
) -> None:
    assert bool(re.search(CREDENTIALS_IN_REPOSITORY, repository)) is refused


def test_each_table_has_a_use_row_that_names_its_lanes() -> None:
    for table in ('backup_targets', 'backup_runs'):
        assert len(TABLE_USE[table]) == 3
        assert all(TABLE_USE[table])
