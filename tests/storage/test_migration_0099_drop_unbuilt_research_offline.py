"""Revision 0099_drop_unbuilt_research with no database: the research tables and columns no feature was built on are
dropped, every statement may be replayed, the downgrade puts each back, and the models no longer declare them.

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
from src.domain import clustering_vocab


MODULE = 'src.db.migrations.versions.0099_drop_unbuilt_research'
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


def test_the_revision_chains_on_0098_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0099_drop_unbuilt_research' != HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0098_drop_unused_schema'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_upgrade_drops_exactly_the_planned_tables_columns_and_function() -> None:
    up = upgrade_sql()
    assert set(re.findall(r'DROP TABLE IF EXISTS (\w+)', up)) == plan.DROPPED_TABLES_0099
    assert 'DROP TABLE ' not in up.replace('DROP TABLE IF EXISTS', '')
    dropped: dict[str, list[str]] = {}
    for table, actions in re.findall(r'ALTER TABLE (\w+) ((?:DROP COLUMN [^;]+))', up):
        dropped[table] = re.findall(r'DROP COLUMN IF EXISTS (\w+)', actions)
        assert actions.count('DROP COLUMN') == len(dropped[table]), 'every drop is IF EXISTS'
    assert {t: tuple(c) for t, c in dropped.items()} == plan.DROPPED_COLUMNS_0099
    assert set(re.findall(r'DROP FUNCTION IF EXISTS (\w+)\(\)', up)) == plan.DROPPED_FUNCTIONS_0099
    assert 'CASCADE' not in up


def test_the_key_into_a_dropped_table_goes_before_the_table() -> None:
    up = upgrade_sql()
    assert up.index("SET LOCAL lock_timeout = '60s'") < up.index('ALTER TABLE')
    assert up.index('DROP COLUMN IF EXISTS calibration_id') < up.index(
        'DROP TABLE IF EXISTS cluster_calibrations'
    )
    assert up.index('DROP TABLE IF EXISTS cluster_calibrations') < up.index('DROP FUNCTION')
    tables = re.findall(r'ALTER TABLE (\w+) DROP COLUMN', up)
    assert sorted(tables) == sorted(set(tables)) == sorted(plan.DROPPED_COLUMNS_0099)


def test_the_downgrade_puts_back_every_table_column_and_rule() -> None:
    down = downgrade_sql()
    created = set(re.findall(r'CREATE TABLE IF NOT EXISTS (\w+) \(', down))
    assert created == plan.DROPPED_TABLES_0099
    added = {
        (table, column)
        for table, actions in re.findall(r'ALTER TABLE (\w+) ((?:ADD COLUMN [^;]+))', down)
        for column in re.findall(r'ADD COLUMN IF NOT EXISTS (\w+)', actions)
    }
    assert added == {(t, c) for t, cs in plan.DROPPED_COLUMNS_0099.items() for c in cs}
    indexes = set(re.findall(r'CREATE INDEX IF NOT EXISTS (\w+)', down))
    assert indexes == plan.DROPPED_INDEXES_0099
    for check in plan.DROPPED_CHECKS_0099:
        assert f'CONSTRAINT {check} CHECK' in down, check
    for table, policy in plan.DROPPED_POLICIES_0099:
        assert f'CREATE POLICY {policy} ON {table}' in down
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in down
    for table, trigger in plan.DROPPED_TRIGGERS_0099:
        assert f'CREATE TRIGGER {trigger} BEFORE DELETE OR UPDATE ON {table}' in down
    assert 'CREATE OR REPLACE FUNCTION cluster_calibrations_immutable() RETURNS trigger' in down
    assert 'SECURITY DEFINER' in down
    restored_keys = set(re.findall(r'CONSTRAINT (fk_\w+) FOREIGN KEY', down))
    assert {
        'fk_cluster_partitions_calibration_id_cluster_calibrations',
        'fk_cluster_identities_promoted_class',
        'fk_assist_loop_runs_preset',
        'fk_config_activation_events_by_user_key_users',
        'fk_cluster_calibrations_project_id_projects',
        'fk_embedding_evaluation_runs_project_id_projects',
    } <= restored_keys
    assert "ADD COLUMN IF NOT EXISTS state text NOT NULL DEFAULT 'assigned'" in down
    assert down.index("state text NOT NULL DEFAULT 'assigned'") < down.index(
        'ALTER COLUMN state DROP DEFAULT'
    )
    # the default is set after the column is back, so the rows written before keep NULL
    assert down.index('ADD COLUMN IF NOT EXISTS by_user_key bigint NULL') < down.index(
        'ALTER COLUMN by_user_key SET DEFAULT op_scope_user()'
    )
    # the table a key references comes back before the key
    assert down.index('CREATE TABLE IF NOT EXISTS cluster_calibrations') < down.index(
        'REFERENCES cluster_calibrations(id)'
    )


def test_the_models_no_longer_declare_what_was_dropped() -> None:
    assert not plan.DROPPED_TABLES_0099 & set(METADATA.tables)
    for table, columns in plan.DROPPED_COLUMNS_0099.items():
        assert not set(columns) & set(METADATA.tables[table].columns.keys()), table
    declared = {i.name for t in METADATA.tables.values() for i in t.indexes}
    assert not plan.DROPPED_INDEXES_0099 & declared
    checks = {c.name for t in METADATA.tables.values() for c in t.constraints}
    assert not plan.DROPPED_CHECKS_0099 & checks
    assert not plan.DROPPED_TABLES_0099 & set(TABLE_USE)
    assert not {'CALIBRATION_KINDS', 'NAME_SOURCES', 'MEMBERSHIP_STATES'} & set(
        vars(clustering_vocab)
    )
