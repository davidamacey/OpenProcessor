"""Revision 0115_share_upload_reservations with no database: the table of the places an upload holds on a link, its
keys, checks, indexes and row security, the downgrade and the model that must match.

The expectations are written in ``tests/db/_share_reservation_plan.py``, never read from the revision. What needs a
server (the SQL running, the model equal to the migrated schema) is ``tests/db/test_migrations.py`` and
``tests/db/test_schema_matches_plan.py``.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache

import _share_reservation_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE


MODULE = 'src.db.migrations.versions.0115_share_upload_reservations'
TABLE = 'share_upload_reservations'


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


def test_the_revision_chains_on_0114_and_is_the_head_or_reached_from_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0115_share_upload_reservations'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0114_obb_stage_and_column'
    assert code_head() == HEAD
    revision = code_head()
    while revision != module.revision:
        revision = importlib.import_module(f'src.db.migrations.versions.{revision}').down_revision


def test_the_table_has_the_columns_of_the_plan_in_order_and_is_project_scoped() -> None:
    up = _render('upgrade')
    created = create_tables(_script('upgrade'))
    assert set(created) == plan.TABLES
    assert create_table_columns(created[TABLE]) == list(plan.COLUMNS[TABLE])
    assert f'ALTER TABLE {TABLE} ENABLE ROW LEVEL SECURITY;' in up
    assert f'ALTER TABLE {TABLE} FORCE ROW LEVEL SECURITY;' in up
    for table, name in plan.POLICIES:
        assert f'CREATE POLICY {name} ON {table} FOR ALL' in up


def test_the_table_carries_its_keys_checks_and_references() -> None:
    created = create_tables(_script('upgrade'))[TABLE]
    assert 'reservation_key bigint GENERATED ALWAYS AS IDENTITY' in created
    assert 'CONSTRAINT pk_share_upload_reservations PRIMARY KEY (reservation_key)' in created
    for name in plan.NAMED_CHECKS:
        assert f'CONSTRAINT {name} CHECK' in created
    for table, column, referenced, _rule in plan.FOREIGN_KEYS:
        assert f'CONSTRAINT fk_{table}_{column}_{referenced} FOREIGN KEY ({column})' in created
    assert created.count('ON DELETE CASCADE') == len(plan.FOREIGN_KEYS)


def test_the_revision_and_the_model_have_the_same_indexes_and_a_bounded_lock_wait() -> None:
    up = _render('upgrade')
    made = set(re.findall(r'CREATE INDEX IF NOT EXISTS (\w+) ON ', up))
    assert made == plan.PLAIN_INDEXES
    table = Base.metadata.tables[TABLE]
    assert {index.name for index in table.indexes} == plan.PLAIN_INDEXES
    assert [c.name for c in table.columns] == list(plan.COLUMNS[TABLE])
    assert TABLE in TABLE_USE
    assert up.index("SET LOCAL lock_timeout = '60s'") < up.index('CREATE TABLE')


def test_the_downgrade_drops_the_table() -> None:
    down = _render('downgrade')
    assert f'DROP TABLE IF EXISTS {TABLE};' in down
