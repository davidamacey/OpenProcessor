"""Revision 0051_knowledge_graph rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_graph_schema_plan.py``, never read from the models or the migration. What only a
server can answer (that the SQL runs on a fresh and on an installed database, that the planner uses each index as
the application role) is in ``tests/db/test_knowledge_graph_upgrade.py`` and ``tests/db/test_graph_plans.py``
(pending the wave run).
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from typing import TYPE_CHECKING, cast

import _graph_schema_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint

from scripts.db import migrate
from src.db.base import Base
from src.db.models.analysis import ANALYSER_KINDS
from src.db.models.gallery import ENTITY_KINDS
from src.db.models.library_advanced import MEMORY_KINDS
from src.db.models.library_graph import PLACE_SOURCES
from src.db.schema_check import code_head
from src.services.erasure import catalogue


if TYPE_CHECKING:
    from sqlalchemy import Table

MODULE = 'src.db.migrations.versions.0051_knowledge_graph'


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
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(kind IN \(([^)]*)\)\)', sql
    )
    assert len(found) == 1, (table, name)
    return tuple(re.findall(r"'([^']*)'", found[0]))


def test_the_revision_follows_the_ingest_source_errors_index_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0051_knowledge_graph'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0050_ingest_source_errors_index'
    # later revisions chain after it; 0070_transcript_link_key is the head now
    assert code_head() == HEAD
    assert (
        ScriptDirectory.from_config(migrate.alembic_config())
        .get_revision('0052_ui_preferences')
        .down_revision
        == module.revision
    )


def test_it_creates_the_four_planned_tables_with_their_columns_in_order() -> None:
    sql = upgrade_sql()
    assert sorted(re.findall(r'^CREATE TABLE (\w+)', sql, flags=re.M)) == sorted(plan.TABLES)
    created = create_tables(sql)
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_every_new_table_is_closed_by_row_level_security() -> None:
    sql = upgrade_sql()
    for table in plan.TABLES:
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY;' in sql, table
    found = {(m[1], m[0]) for m in re.findall(r'CREATE POLICY (p_(\w+)_project) ON', sql)}
    assert found == {(t, p) for t, p in plan.POLICIES}


def test_a_relation_is_keyed_by_source_relation_and_target_and_goes_with_both_entities() -> None:
    created = create_tables(upgrade_sql())['entity_relations']
    assert 'PRIMARY KEY (src_key, relation, dst_key)' in created
    assert 'FOREIGN KEY (src_key) REFERENCES entities(entity_key) ON DELETE CASCADE' in created
    assert 'FOREIGN KEY (dst_key) REFERENCES entities(entity_key) ON DELETE CASCADE' in created
    assert "support bigint[] NOT NULL DEFAULT '{}'" in created
    assert 'built_on date NOT NULL' in created
    assert 'weight real NOT NULL' in created


def test_the_relation_checks_are_the_planned_lists_and_bounds() -> None:
    created = create_tables(upgrade_sql())['entity_relations']
    relation = re.search(r'ck_entity_relations_relation CHECK \(relation IN \(([^)]*)\)\)', created)
    assert relation
    assert tuple(re.findall(r"'([^']*)'", relation.group(1))) == plan.RELATIONS
    basis = re.search(
        r'ck_entity_relations_basis CHECK \(basis IS NULL OR basis IN \(([^)]*)\)', created
    )
    assert basis
    assert tuple(re.findall(r"'([^']*)'", basis.group(1))) == plan.BASES
    assert 'CHECK (src_key <> dst_key)' in created
    assert 'CHECK (n_events >= 0 AND n_days >= 0 AND n_photos >= 0)' in created
    assert 'CHECK (weight >= 0)' in created


def test_the_place_details_checks_are_the_planned_lists() -> None:
    created = create_tables(upgrade_sql())['place_details']
    kinds = re.search(r'ck_place_details_place_kind CHECK \(place_kind IN \(([^)]*)\)\)', created)
    sources = re.search(r'ck_place_details_source CHECK \(source IN \(([^)]*)\)\)', created)
    assert kinds
    assert sources
    assert tuple(re.findall(r"'([^']*)'", kinds.group(1))) == plan.PLACE_KINDS
    assert tuple(re.findall(r"'([^']*)'", sources.group(1))) == plan.PLACE_SOURCES
    assert 'holiday_key text NOT NULL' in create_tables(upgrade_sql())['holiday_details']
    assert 'country_code char(2) NOT NULL' in create_tables(upgrade_sql())['holiday_details']


def test_every_planned_check_and_foreign_key_is_in_the_render() -> None:
    sql = upgrade_sql()
    for name in plan.NAMED_CHECKS:
        assert f'CONSTRAINT {name} CHECK' in sql, name
    for table, column, ref, action in plan.FOREIGN_KEYS:
        created = create_tables(sql)[table]
        on_delete = ' ON DELETE CASCADE' if action == 'c' else ''
        assert re.search(
            rf'FOREIGN KEY \({column}\) REFERENCES {ref}\(\w+\){on_delete}(?:,|\n)', created
        ), (table, column)


def test_the_indexes_are_the_planned_ones_each_for_one_query() -> None:
    sql = upgrade_sql()
    assert set(re.findall(r'CREATE INDEX (\w+) ON', sql)) == plan.BTREE_INDEXES | plan.GIN_INDEXES
    assert set(re.findall(r'CREATE UNIQUE INDEX (\w+) ON', sql)) == plan.UNIQUE_INDEXES
    assert (
        'CREATE INDEX ix_entity_relations_src ON entity_relations '
        '(project_id, relation, src_key, last_at DESC);'
    ) in sql
    assert (
        'CREATE INDEX ix_entity_relations_dst ON entity_relations (dst_key, relation, last_at DESC);'
    ) in sql
    assert (
        'CREATE INDEX ix_entity_relations_support ON entity_relations '
        'USING gin (project_id, relation, support);'
    ) in sql
    assert (
        'CREATE UNIQUE INDEX uq_place_details_key ON place_details (project_id, place_key) '
        'WHERE place_key IS NOT NULL;'
    ) in sql
    assert (
        'CREATE INDEX ix_group_details_list ON group_details '
        '(project_id, n_days DESC, entity_key DESC);'
    ) in sql


def test_the_located_photo_index_is_partial_and_built_before_anything_else_without_blocking_writes() -> (
    None
):
    sql = ' '.join(upgrade_sql().split())
    index = (
        'CREATE INDEX CONCURRENTLY ix_photo_state_located_taken ON photo_state '
        '(project_id, taken_local, photo_key) WHERE lat IS NOT NULL;'
    )
    assert index in sql
    assert sql.index(index) < sql.index('CREATE TABLE'), (
        'a failure of the concurrent build must leave nothing else done, so a second run is safe'
    )
    assert sql.index('DROP INDEX CONCURRENTLY IF EXISTS ix_photo_state_located_taken') < sql.index(
        index
    )


@pytest.mark.parametrize(('table', 'name'), sorted(plan.WIDENED))
def test_each_closed_list_grows_by_exactly_the_planned_values_and_is_validated(
    table: str, name: str
) -> None:
    sql = upgrade_sql()
    new = _list(sql, table, name)
    old = _list(downgrade_sql(), table, name)
    assert new == (*old, *plan.WIDENED[table, name])
    assert f'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK' in sql
    drop = sql.index(f'ALTER TABLE {table} DROP CONSTRAINT {name};')
    add = sql.index(f'ALTER TABLE {table} ADD CONSTRAINT {name}')
    validate = sql.index(f'ALTER TABLE {table} VALIDATE CONSTRAINT {name};')
    assert drop < add < validate
    assert ') NOT VALID;' in sql[add:validate]


def test_the_models_hold_the_widened_lists() -> None:
    for (table, name), added in plan.WIDENED.items():
        in_models = {
            'entities': ENTITY_KINDS,
            # 0058 appends the two analysers of the library's plate reading, 0082 two and 0085 two more
            'analysers': ANALYSER_KINDS[:-6],
            'memory_details': MEMORY_KINDS,
        }[table]
        assert _list(upgrade_sql(), table, name) == in_models
        assert set(added) <= set(in_models)


def test_event_details_gains_a_nullable_away_evidence_with_its_check() -> None:
    sql = upgrade_sql()
    assert 'ALTER TABLE event_details ADD COLUMN away_evidence text NULL;' in sql
    assert (
        'ALTER TABLE event_details ADD CONSTRAINT ck_event_details_away_evidence CHECK '
        "(away_evidence IS NULL OR away_evidence IN ('located', 'estimated', 'timezone'));"
    ) in sql
    names = [c.name for c in Base.metadata.tables['event_details'].columns]
    assert names[-1] == 'away_evidence'


def test_the_definer_function_reads_the_gin_index_for_the_bound_project_only() -> None:
    sql = upgrade_sql()
    start = sql.index('CREATE OR REPLACE FUNCTION public.op_relations_touching')
    function = sql[start : sql.index('END $f$', start)]
    assert 'SECURITY DEFINER' in function
    assert 'v_project uuid := public.op_bound_project_strict()' in function
    assert (
        'r.project_id = v_project AND r.relation = q_relation AND r.support && q_events' in function
    )
    assert 'SET search_path = pg_catalog, pg_temp' in function
    assert 'REVOKE ALL ON FUNCTION public.op_relations_touching(text, bigint[]) FROM PUBLIC;' in sql
    assert sql.index('CREATE TABLE entity_relations') < sql.index('CREATE OR REPLACE FUNCTION')
    assert set(re.findall(r'FUNCTION public\.(\w+)\(', function)) == plan.FUNCTIONS


def test_the_downgrade_drops_the_function_then_the_tables_then_the_column_and_the_index_last() -> (
    None
):
    down = downgrade_sql()
    steps = [
        'DROP FUNCTION public.op_relations_touching(text, bigint[]);',
        'DROP TABLE holiday_details;',
        'DROP TABLE group_details;',
        'DROP TABLE place_details;',
        'DROP TABLE entity_relations;',
        'ALTER TABLE event_details DROP COLUMN away_evidence;',
        "DELETE FROM entities WHERE kind IN ('frequent_place', 'social_group', 'holiday');",
        'DROP INDEX CONCURRENTLY IF EXISTS ix_photo_state_located_taken;',
    ]
    positions = [down.index(step) for step in steps]
    assert positions == sorted(positions)


def test_the_downgrade_removes_the_rows_of_the_new_kinds_before_the_old_lists_return() -> None:
    down = downgrade_sql()
    memories = (
        'DELETE FROM entities WHERE entity_key IN (SELECT entity_key FROM memory_details '
        "WHERE kind IN ('group', 'last_seen'));"
    )
    assert down.index(memories) < down.index(
        'ALTER TABLE memory_details ADD CONSTRAINT ck_memory_details_kind'
    )
    assert down.index('DELETE FROM entities WHERE kind IN') < down.index(
        'ALTER TABLE entities ADD CONSTRAINT ck_entities_kind'
    )
    assert 'DELETE FROM analysers' not in down, 'an analyzer row is immutable'
    analysers = down[down.index('ALTER TABLE analysers ADD CONSTRAINT') :]
    assert ') NOT VALID;' in analysers.split(';')[0] + ';'
    assert 'VALIDATE CONSTRAINT ck_analysers_kind' not in down


def test_the_models_hold_the_planned_tables_columns_and_indexes() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    graph_indexes = {i.name for t in plan.TABLES for i in Base.metadata.tables[t].indexes}
    assert graph_indexes == plan.PLAIN_INDEXES | {'uq_place_details_key'}
    state = {i.name for i in Base.metadata.tables['photo_state'].indexes}
    assert 'ix_photo_state_located_taken' in state
    assert {
        i.name
        for i in Base.metadata.tables['entity_relations'].indexes
        if i.dialect_options['postgresql']['using'] == 'gin'
    } == plan.GIN_INDEXES


def test_the_closed_lists_of_the_models_are_the_plans() -> None:
    from src.db.models.library_advanced import EventDetail
    from src.domain import graph_model

    assert graph_model.RELATIONS == plan.RELATIONS
    assert graph_model.BASES == plan.BASES
    assert graph_model.PLACE_KINDS == plan.PLACE_KINDS
    assert graph_model.AWAY_EVIDENCE == plan.AWAY_EVIDENCE
    assert PLACE_SOURCES == plan.PLACE_SOURCES
    table = cast('Table', EventDetail.__table__)
    check = next(
        c
        for c in table.constraints
        if isinstance(c, CheckConstraint) and c.name == 'ck_event_details_away_evidence'
    )
    assert "'located', 'estimated', 'timezone'" in str(check.sqltext)


def test_erasing_an_entity_reaches_every_relation_and_detail_row_through_the_entity_key() -> None:
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('entity_relations', 'src_key', 'cascade', 'entities') in reach
    assert ('entity_relations', 'dst_key', 'cascade', 'entities') in reach
    for table in ('place_details', 'group_details', 'holiday_details'):
        assert (table, 'entity_key', 'cascade', 'entities') in reach


def test_every_new_table_says_who_writes_and_who_reads_it() -> None:
    from src.db.table_use import TABLE_USE

    assert plan.TABLES - set(TABLE_USE) == set()
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in plan.TABLES)
