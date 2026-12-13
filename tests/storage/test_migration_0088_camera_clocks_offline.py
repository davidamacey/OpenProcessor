"""Revision 0088_camera_clocks with no database (plan 17 section 8, card CQ12): the clock table, its unique index and
checks, the digest index of ``photo_capture``, the downgrade, and the model and registries that must match.

The expectations are written in ``tests/db/_camera_clock_plan.py`` from the plan, never read from the revision. What
needs a server (the SQL running, the model equal to the migrated schema, the plans of the reads) is
``tests/db/test_migrations.py``, ``tests/db/test_schema_matches_plan.py`` and ``tests/db/test_camera_clock_plans.py``,
pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _camera_clock_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.base import Base
from src.db.models.camera_clocks import CameraClock
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE
from src.domain import camera_clock


MODULE = 'src.db.migrations.versions.0088_camera_clocks'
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


def test_the_revision_chains_on_0087_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0088_camera_clocks'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0087_box_quality'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD != module.revision


def test_the_table_is_created_once_with_the_columns_of_the_plan_in_order() -> None:
    created = create_tables(upgrade_sql())
    assert set(created) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table
    assert 'camera_clock_key bigint GENERATED ALWAYS AS IDENTITY' in created['camera_clocks']
    assert 'raw_from timestamp NULL' in created['camera_clocks']
    assert 'raw_to timestamp NULL' in created['camera_clocks']
    assert 'CONSTRAINT pk_camera_clocks PRIMARY KEY (camera_clock_key)' in created['camera_clocks']


def test_the_table_is_project_scoped_with_the_forced_policy() -> None:
    up = upgrade_sql()
    created = create_tables(up)
    for table, policy in plan.POLICIES:
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in up
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in up
        assert f'CREATE POLICY {policy} ON {table} FOR ALL' in up
        assert 'project_id uuid NOT NULL' in created[table]
    assert 'ON DELETE CASCADE' in created['camera_clocks']


def test_the_checks_hold_the_offset_to_a_year_and_the_range_to_an_order() -> None:
    up = _flat(upgrade_sql())
    for name in plan.NAMED_CHECKS:
        assert re.search(rf'CONSTRAINT {name} CHECK', up), name
    bound = plan.MAX_OFFSET_SECONDS
    assert f'offset_seconds <> 0 AND offset_seconds BETWEEN -{bound} AND {bound}' in up
    assert 'raw_from IS NULL OR raw_to IS NULL OR raw_from < raw_to' in up


def test_one_segment_per_start_of_a_body_with_a_null_start_counting_as_one() -> None:
    up = _flat(upgrade_sql())
    assert (
        'CREATE UNIQUE INDEX IF NOT EXISTS uq_camera_clocks_segment ON camera_clocks '
        '(project_id, camera_key, raw_from) NULLS NOT DISTINCT'
    ) in up


def test_the_digest_index_is_built_concurrently_after_the_table_and_outside_its_transaction() -> (
    None
):
    up = _flat(upgrade_sql())
    assert (
        'CREATE INDEX CONCURRENTLY ix_photo_capture_camera_digest ON photo_capture '
        '(project_id, camera_digest, photo_key) WHERE camera_digest IS NOT NULL'
    ) in up
    assert (
        'ALTER TABLE photo_capture ADD COLUMN IF NOT EXISTS camera_digest text '
        "GENERATED ALWAYS AS (md5(CASE WHEN camera_serial IS NOT NULL THEN 'serial:' || camera_serial "
        "WHEN camera_model IS NOT NULL THEN 'model:' || coalesce(camera_make, '') || '|' || camera_model END)) STORED"
    ) in up
    assert up.index('ADD COLUMN IF NOT EXISTS camera_digest') < up.index(
        'CREATE INDEX CONCURRENTLY'
    )
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_photo_capture_camera_digest' in up
    assert up.index('CREATE TABLE camera_clocks') < up.index('CREATE INDEX CONCURRENTLY')
    assert "SET LOCAL lock_timeout = '60s'" in up
    assert up.index("SET LOCAL lock_timeout = '60s'") < up.index('CREATE TABLE camera_clocks')


def test_the_downgrade_drops_the_index_then_the_table() -> None:
    down = _flat(downgrade_sql())
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_photo_capture_camera_digest' in down
    assert 'ALTER TABLE photo_capture DROP COLUMN IF EXISTS camera_digest' in down
    assert 'DROP TABLE IF EXISTS camera_clocks' in down
    assert (
        down.index('DROP INDEX CONCURRENTLY')
        < down.index('DROP COLUMN IF EXISTS camera_digest')
        < down.index('DROP TABLE IF EXISTS camera_clocks')
    )


def test_the_revision_names_no_live_constant_it_could_follow() -> None:
    text = (Path('src/db/migrations/schema_0088') / 'changes.py').read_text()
    assert 'src.db.models' not in text
    assert 'src.domain' not in text, 'a released revision keeps what it did: names are written out'


def test_the_key_the_index_holds_is_the_key_the_code_makes() -> None:
    from src.db.migrations.schema_0088 import changes

    assert changes.KEY_SQL == camera_clock.KEY_SQL
    assert f'md5({changes.KEY_SQL})' == camera_clock.DIGEST_SQL
    assert changes.DIGEST_COLUMN == camera_clock.DIGEST_COLUMN


def test_the_model_column_is_the_stored_generated_digest() -> None:
    column = Base.metadata.tables['photo_capture'].columns['camera_digest']
    assert column.computed is not None
    assert column.computed.persisted
    assert str(column.computed.sqltext) == camera_clock.DIGEST_SQL


# --- the model ----------------------------------------------------------------------------------


def test_the_model_carries_the_columns_of_the_plan_in_order() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    assert CameraClock.__tablename__ == 'camera_clocks'


def test_the_model_indexes_and_checks_are_the_plans() -> None:
    modelled = {i.name for t in Base.metadata.tables.values() for i in t.indexes}
    assert {*plan.PLAIN_INDEXES, *plan.PARTIAL_INDEXES} <= modelled
    checks = {c.name for t in Base.metadata.tables.values() for c in t.constraints if c.name}
    assert checks >= plan.NAMED_CHECKS, sorted(plan.NAMED_CHECKS - checks)
    segment = next(
        i
        for i in Base.metadata.tables['camera_clocks'].indexes
        if i.name == 'uq_camera_clocks_segment'
    )
    assert segment.unique
    assert segment.dialect_options['postgresql']['nulls_not_distinct']
    assert [c.name for c in segment.columns] == ['project_id', 'camera_key', 'raw_from']


def test_the_model_bound_is_the_plans_bound() -> None:
    from src.db.models.camera_clocks import MAX_OFFSET_SECONDS

    assert MAX_OFFSET_SECONDS == plan.MAX_OFFSET_SECONDS


# --- the registries -----------------------------------------------------------------------------


@pytest.mark.parametrize('table', sorted(plan.TABLES))
def test_the_new_table_is_in_the_registries(table: str) -> None:
    assert table in TABLE_USE
    assert len(TABLE_USE[table]) == 3
