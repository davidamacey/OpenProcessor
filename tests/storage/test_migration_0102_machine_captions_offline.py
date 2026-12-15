"""Revision 0102_photo_machine_captions with no database (plan 23 card F18a): the table of the short captions a vision
model writes for a library's photos, its key, checks, index and row security, the downgrade, and the model and
registries that must match.

The expectations are written in ``tests/db/_captions_plan.py``, never read from the revision. What needs a server (the
SQL running, the model equal to the migrated schema, the plans of the reads) is ``tests/db/test_migrations.py``,
``tests/db/test_schema_matches_plan.py`` and ``tests/db/test_photo_machine_captions_plans.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _captions_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models.photos import PhotoMachineCaption
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE
from src.domain import photo_refresh
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0102_photo_machine_captions'
VERSIONS = Path('src/db/migrations/versions')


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


def _flat(sql: str) -> str:
    return ' '.join(sql.split())


def test_the_revision_chains_on_0101_and_is_the_head_or_reached_from_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0102_photo_machine_captions'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0101_drop_registry_migrated'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_table_is_created_once_with_the_columns_of_the_plan_in_order() -> None:
    created = create_tables(upgrade_sql())
    assert set(created) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_the_table_is_project_scoped_with_the_forced_policy() -> None:
    up = upgrade_sql()
    created = create_tables(up)
    for table, policy in plan.POLICIES:
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in up
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in up
        assert f'CREATE POLICY {policy} ON {table} FOR ALL' in up
        assert 'project_id uuid NOT NULL' in created[table]
        assert 'photo_key bigint NOT NULL' in created[table]
        assert 'text text NOT NULL' in created[table]
        assert 'model_label text NOT NULL' in created[table]


def test_the_key_is_the_project_and_the_photo_and_the_foreign_keys_cascade() -> None:
    created = create_tables(upgrade_sql())['photo_machine_captions']
    assert 'CONSTRAINT pk_photo_machine_captions PRIMARY KEY (project_id, photo_key)' in created
    actions = {'c': ' ON DELETE CASCADE', 'n': ' ON DELETE SET NULL', 'a': ''}
    for table, column, referenced, action in plan.FOREIGN_KEYS:
        assert table == 'photo_machine_captions'
        found = re.search(
            rf'FOREIGN KEY \({column}\) REFERENCES {referenced} ?\(\w+\)( ON DELETE (?:CASCADE|SET NULL))?',
            created,
        )
        assert found, (table, column)
        assert (found.group(1) or '') == actions[action], (table, column)


def test_the_checks_are_named_and_bound_the_text_and_the_label() -> None:
    up = _flat(upgrade_sql())
    for name in plan.NAMED_CHECKS:
        assert re.search(rf'CONSTRAINT {name} CHECK', up), name
    assert f'length(text) BETWEEN 1 AND {plan.TEXT_MAX}' in up
    assert f'length(model_label) BETWEEN 1 AND {plan.LABEL_MAX}' in up


def test_the_photo_foreign_key_is_led_by_an_index_and_the_project_one_by_the_key() -> None:
    up = _flat(upgrade_sql())
    for name in plan.PLAIN_INDEXES:
        assert f'CREATE INDEX IF NOT EXISTS {name} ON photo_machine_captions (photo_key)' in up, (
            name
        )
    assert 'ix_photo_machine_captions_project_id' not in up


def test_a_lock_wait_is_bounded_before_the_first_statement() -> None:
    up = _flat(upgrade_sql())
    assert "SET LOCAL lock_timeout = '60s'" in up
    assert up.index("SET LOCAL lock_timeout = '60s'") < up.index('CREATE TABLE')


def test_the_downgrade_drops_the_table() -> None:
    down = _flat(downgrade_sql())
    assert 'DROP TABLE IF EXISTS photo_machine_captions' in down


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = (Path('src/db/migrations/schema_0102') / 'changes.py').read_text()
    assert 'src.db.models' not in text, (
        'a released revision keeps what it did: names are written out'
    )


# --- the model ----------------------------------------------------------------------------------


def test_the_model_carries_the_columns_of_the_plan_in_order() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    assert PhotoMachineCaption.__tablename__ == 'photo_machine_captions'
    key = [c.name for c in Base.metadata.tables['photo_machine_captions'].primary_key.columns]
    assert key == ['project_id', 'photo_key']


def test_the_model_indexes_and_checks_are_the_plans() -> None:
    modelled = {i.name for t in Base.metadata.tables.values() for i in t.indexes}
    assert modelled >= plan.PLAIN_INDEXES, sorted(plan.PLAIN_INDEXES - modelled)
    checks = {c.name for t in Base.metadata.tables.values() for c in t.constraints if c.name}
    assert checks >= plan.NAMED_CHECKS, sorted(plan.NAMED_CHECKS - checks)


# --- the registries -----------------------------------------------------------------------------


def test_the_table_is_in_the_registries() -> None:
    assert 'photo_machine_captions' in TABLE_USE
    assert len(TABLE_USE['photo_machine_captions']) == 3
    assert 'photo_machine_captions' in catalogue.tables()
    assert 'photo_machine_captions' in catalogue.cascade_tables()
    assert photo_refresh.REFRESH_POLICY['photo_machine_captions'] == 'rederive'
    assert photo_refresh.CLEAR_CONDITION['photo_machine_captions'] == 'ledger'


def test_the_catalogue_reaches_the_table_through_the_photo_cascade() -> None:
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('photo_machine_captions', 'photo_key', 'cascade', 'photos') in reach
