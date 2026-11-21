"""Revision 0016b_cluster_runs rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_storage_plan.py`` (written from 15a section 2.3 and 15b
section 6.1), never read from the models or the migration. What only a server can answer is in
``tests/db/test_schema_matches_plan.py`` and ``tests/db/test_storage_schema_matches_plan.py``.
"""

from __future__ import annotations

import importlib
import io
import re

import _storage_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

from src.db.base import Base


REVISION = 'src.db.migrations.versions.0016b_cluster_runs'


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


def test_the_revision_follows_the_gate_skip_index() -> None:
    module = importlib.import_module(REVISION)
    assert module.revision == '0016b_cluster_runs'
    assert module.down_revision == '0016_gate_skip'


def test_it_creates_exactly_the_cluster_summaries(upgrade: str) -> None:
    assert sorted(re.findall(r'^CREATE TABLE (\w+) \(', upgrade, flags=re.M)) == sorted(
        plan.TABLES_0016B
    )


@pytest.mark.parametrize('table', sorted(plan.TABLES_0016B))
def test_each_summary_has_the_planned_columns_in_order(table: str, upgrade: str) -> None:
    body = re.search(rf'^CREATE TABLE {table} \((.*?)\n\)', upgrade, flags=re.M | re.S)
    assert body is not None
    columns = [
        line.split()[0]
        for line in body.group(1).splitlines()
        if line.strip() and not line.strip().startswith('CONSTRAINT')
    ]
    assert columns == list(plan.COLUMNS_0016B[table])


@pytest.mark.parametrize('table', sorted(plan.TABLES_0016B))
def test_each_summary_is_closed_by_row_level_security(table: str, upgrade: str) -> None:
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY;' in upgrade
    assert f'CREATE POLICY p_{table}_project ON {table}' in upgrade


def test_every_view_applies_the_callers_row_security_and_reads_its_kind(upgrade: str) -> None:
    views = re.findall(r'^CREATE VIEW (\w+) WITH \(security_invoker = true\)', upgrade, flags=re.M)
    assert set(views) == plan.VIEWS_0016B
    for kind, view in enumerate(
        (
            'sum_cluster_now',
            'sum_cluster_class_now',
            'sum_cluster_review_now',
            'sum_cluster_dup_now',
        ),
        start=7,
    ):
        body = upgrade.split(f'CREATE VIEW {view}')[1].split(';', maxsplit=1)[0]
        assert f'FROM sum_deltas WHERE kind = {kind}' in body
        assert 'UNION ALL' in body


def test_the_membership_key_is_an_integer_and_both_indexes_are_the_plans(upgrade: str) -> None:
    assert 'ADD COLUMN subject_key bigint NOT NULL' in upgrade
    assert 'PRIMARY KEY (partition_id, subject_key)' in upgrade
    assert (
        'CREATE INDEX ix_cluster_memberships_cluster ON cluster_memberships '
        '(partition_id, cluster_uid, score DESC NULLS LAST, subject_key DESC)'
    ) in upgrade
    assert (
        'CREATE INDEX ix_cluster_memberships_score ON cluster_memberships '
        '(partition_id, score, subject_key)'
    ) in upgrade


def test_the_wipe_runs_with_the_immutability_triggers_off_and_puts_them_back(upgrade: str) -> None:
    off = upgrade.index('DISABLE TRIGGER cluster_partitions_ready_immutable')
    wipe = upgrade.index('DELETE FROM cluster_partitions')
    on = upgrade.index('ENABLE TRIGGER cluster_partitions_ready_immutable')
    assert off < wipe < on
    assert upgrade.count('DISABLE TRIGGER') == 3
    assert upgrade.count(' ENABLE TRIGGER') == 3


def test_the_delta_foreign_keys_cascade_and_are_indexed(upgrade: str) -> None:
    assert (
        'FOREIGN KEY (partition_id) REFERENCES cluster_partitions(id) ON DELETE CASCADE' in upgrade
    )
    assert 'FOREIGN KEY (run_id) REFERENCES near_dup_runs(id) ON DELETE CASCADE' in upgrade
    assert (
        'ix_sum_deltas_cluster ON sum_deltas (partition_id, cluster_uid, kind) WHERE partition_id IS NOT NULL'
        in upgrade
    )
    assert 'ix_sum_deltas_run_id ON sum_deltas (run_id) WHERE run_id IS NOT NULL' in upgrade
    assert 'ALTER TABLE near_dup_runs ADD COLUMN summaries_named_at timestamptz NULL' in upgrade


def test_the_model_indexes_are_the_ones_the_migration_creates(upgrade: str) -> None:
    migration = {
        name: ' '.join(f'CREATE INDEX {name} ON {rest}'.split())
        for name, rest in re.findall(r'^CREATE INDEX (\w+) ON (.*);$', upgrade, flags=re.M)
    }
    modelled = {
        index.name: ' '.join(
            str(CreateIndex(index).compile(dialect=postgresql.dialect())).replace('\n', ' ').split()
        )
        for table in Base.metadata.tables.values()
        for index in table.indexes
        if index.name in migration
    }
    assert modelled == migration


def test_downgrade_removes_what_upgrade_made(downgrade: str) -> None:
    for table in plan.TABLES_0016B:
        assert f'DROP TABLE {table};' in downgrade
    for view in plan.VIEWS_0016B:
        assert f'DROP VIEW {view};' in downgrade
    for name in plan.PARTIAL_INDEXES_0016B | {'ix_cluster_memberships_score'}:
        assert f'DROP INDEX {name};' in downgrade
    assert 'DROP COLUMN summaries_named_at' in downgrade
    assert 'ADD COLUMN item_key text NOT NULL' in downgrade
