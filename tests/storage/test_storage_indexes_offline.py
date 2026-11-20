"""Revision 0011_storage_indexes rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_storage_plan.py`` (written from 15a section 2.6 and 15b section 6.1),
never read from the models or the migration. What only a server can answer is in
``tests/db/test_storage_schema_matches_plan.py``.
"""

from __future__ import annotations

import importlib
import io
import re

import _storage_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

from src.db.base import Base


REVISION = 'src.db.migrations.versions.0011_storage_indexes'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(REVISION), name)()
    return buffer.getvalue()


@pytest.fixture(scope='module')
def upgrade() -> str:
    return _render('upgrade')


@pytest.fixture(scope='module')
def downgrade() -> str:
    return _render('downgrade')


def test_the_revision_follows_the_ingest_profile_revision() -> None:
    module = importlib.import_module(REVISION)
    assert module.revision == '0011_storage_indexes'
    assert module.down_revision == '0010b_ingest_profile_detectors'


def test_it_creates_exactly_the_summary_tables(upgrade: str) -> None:
    assert sorted(re.findall(r'^CREATE TABLE (\w+) \(', upgrade, flags=re.M)) == sorted(
        plan.TABLES_0011
    )


@pytest.mark.parametrize('table', sorted(plan.TABLES_0011))
def test_each_summary_table_has_the_planned_columns_in_order(table: str, upgrade: str) -> None:
    statement = (
        create_tables(upgrade)[table].rsplit(') WITH (', 1)[0] + ')'
    )  # the storage clause is no column
    assert create_table_columns(statement) == list(plan.COLUMNS_0011[table])


@pytest.mark.parametrize('table', sorted(plan.TABLES_0011))
def test_each_summary_table_is_closed_by_row_level_security(table: str, upgrade: str) -> None:
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in upgrade
    assert f'CREATE POLICY p_{table}_project ON {table}' in upgrade


def test_every_view_applies_the_callers_row_security(upgrade: str) -> None:
    views = dict(re.findall(r'^CREATE VIEW (\w+) WITH \((.*?)\) AS', upgrade, flags=re.M))
    assert set(views) == plan.VIEWS_0011
    assert set(views.values()) == {'security_invoker = true'}


def test_each_now_view_unions_its_base_rows_with_its_pending_deltas(upgrade: str) -> None:
    for view, kind in (
        ('sum_items_now', 1), ('sum_review_now', 2), ('sum_region_now', 3), ('sum_box_now', 4),
        ('sum_photos_now', 5), ('photo_counts_now', 6),
    ):  # fmt: skip
        body = upgrade.split(f'CREATE VIEW {view} ')[1].split(';', maxsplit=1)[0]
        assert 'UNION ALL' in body
        assert f'FROM sum_deltas WHERE kind = {kind}' in body


def test_the_indexes_are_exactly_the_plans(upgrade: str) -> None:
    created = set(re.findall(r'^CREATE INDEX (\w+) ON', upgrade, flags=re.M))
    assert created == plan.PARTIAL_INDEXES_0011 | plan.PLAIN_INDEXES_0011
    partial = {
        name
        for name, rest in re.findall(r'^CREATE INDEX (\w+) ON (.*)$', upgrade, flags=re.M)
        if ' WHERE ' in rest
    }
    assert partial == plan.PARTIAL_INDEXES_0011


def test_the_plain_item_state_foreign_key_index_is_dropped(upgrade: str) -> None:
    dropped = set(re.findall(r'^DROP INDEX (\w+);', upgrade, flags=re.M))
    assert dropped == plan.DROPPED_INDEXES_0011


def test_item_state_gets_its_detector_column_and_the_fold_outputs_in_plan_order(
    upgrade: str,
) -> None:
    added = re.findall(r'^ALTER TABLE (items|item_state) ADD COLUMN (.*);$', upgrade, flags=re.M)
    columns: dict[str, list[str]] = {}
    for table, body in added:
        names = re.findall(
            r'(?:^|, )(?:ADD COLUMN )?(\w+) (?:real|smallint|text|boolean|integer)', body
        )
        columns.setdefault(table, []).extend(names)
    assert {t: tuple(c) for t, c in columns.items()} == plan.ADDED_COLUMNS_0011
    assert 'REFERENCES analysers(analyser_id)' in upgrade


def test_the_state_statistics_and_fillfactors_are_set(upgrade: str) -> None:
    assert 'CREATE STATISTICS st_item_state_class (dependencies, mcv)' in upgrade
    assert 'ALTER COLUMN class_id SET STATISTICS 1000' in upgrade
    assert 'ALTER TABLE item_state SET (fillfactor = 90)' in upgrade
    assert 'autovacuum_vacuum_threshold = 10000' in upgrade  # sum_deltas: the compactor batch


def test_the_model_indexes_are_the_ones_the_migration_creates(upgrade: str) -> None:
    migration = {
        name: ' '.join(f'CREATE INDEX {name} ON {rest}'.split())
        for name, rest in re.findall(r'^CREATE INDEX (\w+) ON (.*);$', upgrade, flags=re.M)
    }
    # 0013 re-creates this one as the composite the operation walk needs
    migration['ix_class_opinions_op'] = (
        'CREATE INDEX ix_class_opinions_op ON class_opinions (op_id, item_key) WHERE op_id IS NOT NULL'
    )
    modelled = {
        index.name: ' '.join(
            str(CreateIndex(index).compile(dialect=postgresql.dialect())).replace('\n', ' ').split()
        )
        for table in Base.metadata.tables.values()
        for index in table.indexes
        if index.name in migration
    }
    assert modelled == migration


def test_downgrade_removes_what_upgrade_made(downgrade: str, upgrade: str) -> None:
    for table in plan.TABLES_0011:
        assert f'DROP TABLE {table};' in downgrade
    for view in plan.VIEWS_0011:
        assert f'DROP VIEW {view};' in downgrade
    for name in plan.PARTIAL_INDEXES_0011 | plan.PLAIN_INDEXES_0011:
        assert f'DROP INDEX {name};' in downgrade
    assert 'CREATE INDEX ix_item_state_project_id ON item_state (project_id);' in downgrade
    assert 'DROP COLUMN detector_analyser_id' in downgrade
