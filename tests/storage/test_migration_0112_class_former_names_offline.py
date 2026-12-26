"""Revision 0112_class_former_names with no database: the table of the names a rename took from a class, its key,
checks and row security, the deployment setting key of the repair, the downgrade and the model that must match.

The expectations are written in ``tests/db/_class_former_names_plan.py``, never read from the revision. What needs a
server (the SQL running, the model equal to the migrated schema) is ``tests/db/test_migrations.py`` and
``tests/db/test_schema_matches_plan.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _class_former_names_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models.projects import DEPLOYMENT_SETTING_KEYS
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE


MODULE = 'src.db.migrations.versions.0112_class_former_names'
TABLE = 'project_class_former_names'
KEYS_BEFORE = [
    'local_vlm_desired',
    'vlm_paused_for_training',
    'active_serving_profile',
    'upgrade_state',
    'model_residency',
    'opentranscribe_link',
    'server_settings',
]


@cache
def _script(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def _render(name: str) -> str:
    """:func:`_script` on one line, for matching a statement however it wraps."""
    return ' '.join(_script(name).split())


def _keys(sql: str) -> list[str]:
    """The names of the deployment setting key check the script adds."""
    found = re.search(r'ck_deployment_settings_key CHECK \(key IN \(([^)]*)\)\)', sql)
    assert found
    return re.findall(r"'(\w+)'", found.group(1))


def test_the_revision_chains_on_0111_and_is_the_head_or_reached_from_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0112_class_former_names'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0111_person_successor'
    assert code_head() == HEAD
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_table_has_the_columns_of_the_plan_in_order_and_is_project_scoped() -> None:
    up = _render('upgrade')
    created = create_tables(_script('upgrade'))
    assert set(created) == plan.TABLES
    assert create_table_columns(created[TABLE]) == list(plan.COLUMNS[TABLE])
    for table, policy in plan.POLICIES:
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in up
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in up
        assert f'CREATE POLICY {policy} ON {table} FOR ALL' in up


def test_the_key_the_foreign_keys_and_the_checks_are_named() -> None:
    created = ' '.join(create_tables(_script('upgrade'))[TABLE].split())
    assert f'CONSTRAINT pk_{TABLE} PRIMARY KEY (project_id, class_id, name_key)' in created
    assert re.search(
        r'FOREIGN KEY \(project_id\) REFERENCES projects ?\(id\) ON DELETE CASCADE', created
    )
    assert (
        f'CONSTRAINT fk_{TABLE}_project_id_project_classes FOREIGN KEY (project_id, class_id) '
        'REFERENCES project_classes (project_id, class_id)'
    ) in created
    for name in plan.NAMED_CHECKS:
        assert f'CONSTRAINT {name} CHECK' in created, name
    assert "source IN ('rename', 'repair')" in created


def test_the_names_waiting_for_a_rebuild_have_their_partial_index() -> None:
    [name] = plan.PARTIAL_INDEXES
    assert (
        f'CREATE INDEX IF NOT EXISTS {name} ON {TABLE} (project_id) '
        "WHERE source = 'repair' AND rebuilt_at IS NULL"
    ) in _render('upgrade')
    [index] = Base.metadata.tables[TABLE].indexes
    assert (index.name, [c.name for c in index.columns]) == (name, ['project_id'])


def test_the_upgrade_bounds_its_lock_wait_and_adds_the_repair_key() -> None:
    up = _render('upgrade')
    assert up.startswith("SET LOCAL lock_timeout = '60s'")
    assert _keys(up) == [*KEYS_BEFORE, plan.NEW_SETTING_KEY]
    assert 'ALTER TABLE deployment_settings VALIDATE CONSTRAINT ck_deployment_settings_key' in up


def test_the_downgrade_deletes_the_mark_restores_the_keys_and_drops_the_table() -> None:
    down = _render('downgrade')
    deleted = down.index(f"DELETE FROM deployment_settings WHERE key = '{plan.NEW_SETTING_KEY}'")
    assert deleted < down.index('ADD CONSTRAINT ck_deployment_settings_key')
    assert _keys(down) == KEYS_BEFORE
    assert f'DROP TABLE IF EXISTS {TABLE}' in down


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = Path('src/db/migrations/schema_0112/changes.py').read_text()
    assert 'src.db.models' not in text
    assert 'src.domain' not in text


def test_the_model_and_the_registries_match_the_plan() -> None:
    table = Base.metadata.tables[TABLE]
    assert [c.name for c in table.columns] == list(plan.COLUMNS[TABLE])
    assert [c.name for c in table.primary_key.columns] == ['project_id', 'class_id', 'name_key']
    checks = {c.name for c in table.constraints if c.name}
    assert checks >= plan.NAMED_CHECKS, sorted(plan.NAMED_CHECKS - checks)
    assert DEPLOYMENT_SETTING_KEYS[-1] == plan.NEW_SETTING_KEY
    assert len(TABLE_USE[TABLE]) == 3
