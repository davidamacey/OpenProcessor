"""Revision 0098_drop_unused_schema with no database: the table and the columns no code uses are dropped, every
statement may be replayed, the downgrade puts each back, and the models no longer declare them.

The expectations are written in ``tests/db/_unused_schema_plan.py`` from plan 24 card Q6, never read from the
revision. What needs a server (the SQL running up and down, the migrated schema equal to the plan, the upgrade from
v0.7.0) is ``tests/db/test_migrations.py``, ``tests/db/test_schema_matches_plan.py`` and
``tests/db/test_upgrade_from_release.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _unused_schema_plan as plan  # tests/db is put on the path by tests/conftest.py
from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db import models
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE


MODULE = 'src.db.migrations.versions.0098_drop_unused_schema'
METADATA = models.ClaimKindRow.metadata  # importing the package registers every table on it
VERSIONS = Path('src/db/migrations/versions')


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def test_the_revision_chains_on_0097_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0098_drop_unused_schema' == HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0097_live_keys_active_jobs'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_upgrade_drops_exactly_the_planned_table_and_columns_and_may_be_replayed() -> None:
    up = upgrade_sql()
    assert set(re.findall(r'DROP TABLE IF EXISTS (\w+)', up)) == plan.DROPPED_TABLES
    assert 'DROP TABLE ' not in up.replace('DROP TABLE IF EXISTS', '')
    dropped: dict[str, list[str]] = {}
    for table, actions in re.findall(r'ALTER TABLE (\w+) ((?:DROP COLUMN [^;]+))', up):
        dropped[table] = re.findall(r'DROP COLUMN IF EXISTS (\w+)', actions)
        assert actions.count('DROP COLUMN') == len(dropped[table]), 'every drop is IF EXISTS'
    assert {t: tuple(c) for t, c in dropped.items()} == plan.DROPPED_COLUMNS
    assert 'CASCADE' not in up


def test_each_table_is_locked_once_with_a_bounded_wait() -> None:
    up = upgrade_sql()
    assert up.index("SET LOCAL lock_timeout = '60s'") < up.index('DROP TABLE')
    tables = re.findall(r'ALTER TABLE (\w+) DROP COLUMN', up)
    assert sorted(tables) == sorted(set(tables)) == sorted(plan.DROPPED_COLUMNS)


def test_the_downgrade_puts_back_every_column_the_key_the_index_and_the_table() -> None:
    down = downgrade_sql()
    added = {
        (table, column)
        for table, actions in re.findall(r'ALTER TABLE (\w+) ((?:ADD COLUMN [^;]+))', down)
        for column in re.findall(r'ADD COLUMN IF NOT EXISTS (\w+)', actions)
    }
    assert added == {(t, c) for t, cs in plan.DROPPED_COLUMNS.items() for c in cs}
    assert 'cuda_graphs boolean NOT NULL DEFAULT false' in down
    assert (
        'ADD CONSTRAINT fk_model_engines_build_job_id_jobs FOREIGN KEY (build_job_id) '
        'REFERENCES jobs(id) ON DELETE SET NULL'
    ) in down
    assert (
        'CREATE INDEX IF NOT EXISTS ix_model_engines_build_job_id ON model_engines '
        '(build_job_id) WHERE build_job_id IS NOT NULL'
    ) in down
    assert 'CREATE TABLE IF NOT EXISTS upgrade_runs (' in down
    for part in (
        'id uuid DEFAULT uuidv7() NOT NULL',
        'source_fingerprint text NOT NULL',
        "CONSTRAINT ck_upgrade_runs_status CHECK (status IN ('running', 'completed', 'failed'))",
        'CONSTRAINT pk_upgrade_runs PRIMARY KEY (id)',
    ):
        assert part in down, part
    assert (
        'CREATE UNIQUE INDEX IF NOT EXISTS uq_upgrade_step_done ON upgrade_runs (from_version, step) '
        "WHERE status = 'completed'"
    ) in down


def test_the_models_no_longer_declare_what_was_dropped() -> None:
    assert not plan.DROPPED_TABLES & set(METADATA.tables)
    for table, columns in plan.DROPPED_COLUMNS.items():
        assert not set(columns) & set(METADATA.tables[table].columns.keys()), table
    declared = {i.name for t in METADATA.tables.values() for i in t.indexes}
    assert not plan.DROPPED_INDEXES & declared
    assert not plan.DROPPED_TABLES & set(TABLE_USE)
