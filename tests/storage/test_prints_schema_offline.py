"""Revision 0035_prints_books rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_prints_plan.py`` (written from chapter 12 INTERFACE section 4), never read
from the models or the migration. What only a server can answer (that the SQL runs, that the policies refuse,
that the cascades fire, that the plans use the indexes) is in ``tests/db/test_prints_schema.py``,
``tests/db/test_prints_plans.py`` and the whole-schema comparisons (pending the wave run).
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _prints_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import CheckConstraint

from scripts.db import migrate
from src.db.base import Base
from src.db.schema_check import code_head
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0035_prints_books'
VERSIONS = Path('src/db/migrations/versions')
BASE_HEAD = '0034_library_backup'
"""The head of this branch when the revision was written. Chapter S's 0033 and chapter 11's 0034 are on other
integration branches: the coordinator re-points ``down_revision`` (and this constant) when the lines merge."""
ON_DELETE = {'c': 'CASCADE', 'n': 'SET NULL'}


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


def test_the_revision_chains_on_the_head_it_was_written_against_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0035_prints_books'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert module.down_revision == BASE_HEAD
    assert code_head() == '0037b_library_video_cutover'  # chapter 14 chains 0037 and 0037b after it
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_every_planned_table_is_created_once_in_dependency_order_with_its_columns() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(plan.CREATION_ORDER)
    assert set(plan.CREATION_ORDER) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table


def test_the_nullable_columns_are_exactly_the_interfaces() -> None:
    created = create_tables(upgrade_sql())
    nullable = {
        'print_documents': {'source_entity_key', 'job_id'},
        'print_members': set(),
        'print_outputs': {
            'job_id', 'output_key_store', 'size_bytes', 'page_count', 'report', 'file_deleted_at',
        },
    }  # fmt: skip
    for table, expected in nullable.items():
        found = {
            m.group(1)
            for m in re.finditer(
                r'^\s+(?!CONSTRAINT)(\w+) [^\n]*?\bNULL\b', created[table], flags=re.M
            )
            if ' NOT NULL' not in m.group(0)
        }
        assert found == expected, table
        model = Base.metadata.tables[table]
        assert {c.name for c in model.columns if c.nullable} == expected, table


def test_the_wire_ids_the_revision_and_the_counters_have_the_planned_types_and_defaults() -> None:
    documents = create_tables(upgrade_sql())['print_documents']
    assert 'print_key bigint GENERATED ALWAYS AS IDENTITY' in documents
    assert 'print_id uuid NOT NULL DEFAULT uuidv7()' in documents
    assert 'revision integer NOT NULL DEFAULT 0' in documents
    assert 'n_photos integer NOT NULL' in documents
    for column in ('source_body', 'options', 'layout'):
        assert f'{column} jsonb NOT NULL' in documents
    outputs = create_tables(upgrade_sql())['print_outputs']
    assert 'output_key bigint GENERATED ALWAYS AS IDENTITY' in outputs
    assert 'output_id uuid NOT NULL DEFAULT uuidv7()' in outputs
    assert 'layout_revision integer NOT NULL' in outputs
    assert 'report jsonb NULL' in outputs
    assert 'size_bytes bigint NULL' in outputs
    assert 'page_count integer NULL' in outputs
    assert 'output_key_store text NULL' in outputs


@pytest.mark.parametrize('table', sorted(plan.TABLES - plan.UNPROTECTED))
def test_each_new_project_table_is_closed_by_forced_row_level_security(table: str) -> None:
    sql = upgrade_sql()
    assert 'project_id' in plan.COLUMNS[table]
    assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in sql
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in sql
    expected = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'
    policy = re.search(
        rf'CREATE POLICY p_{table}_project ON {table} FOR ALL USING \((.*?)\) WITH CHECK \((.*?)\);',
        sql,
    )
    assert policy
    assert policy.group(1) == policy.group(2) == expected
    assert (table, f'p_{table}_project') in plan.POLICIES


@pytest.mark.parametrize(('table', 'name'), sorted(plan.TABLE_CHECKS))
def test_each_check_inside_a_new_table_is_the_plans(table: str, name: str) -> None:
    expected = plan.TABLE_CHECKS[table, name]
    found = re.search(
        rf'CONSTRAINT {name} CHECK \(([^\n]*?)\),?\n', create_tables(upgrade_sql())[table]
    )
    assert found
    assert tuple(re.findall(r"'([^']*)'", found.group(1))) == expected
    assert name in plan.NAMED_CHECKS


def test_the_models_carry_the_same_checks_as_the_plan() -> None:
    for (table, name), expected in plan.TABLE_CHECKS.items():
        constraint = next(
            c
            for c in Base.metadata.tables[table].constraints
            if isinstance(c, CheckConstraint) and c.name == name
        )
        assert tuple(re.findall(r"'([^']*)'", str(constraint.sqltext))) == expected, name


def test_the_primary_keys_and_the_unique_keys_are_the_interfaces() -> None:
    created = create_tables(upgrade_sql())
    assert 'PRIMARY KEY (print_key)' in created['print_documents']
    assert 'PRIMARY KEY (print_key, photo_key)' in created['print_members']
    assert 'PRIMARY KEY (output_key)' in created['print_outputs']
    assert (
        'CONSTRAINT uq_print_documents_print_id UNIQUE (project_id, print_id)'
        in created['print_documents']
    )
    assert (
        'CONSTRAINT uq_print_outputs_output_id UNIQUE (project_id, output_id)'
        in created['print_outputs']
    )
    assert re.findall(r'CONSTRAINT (uq_\w+) UNIQUE', '\n'.join(created.values())) == sorted(
        plan.UNIQUE_CONSTRAINTS
    )


def test_each_foreign_key_has_the_planned_delete_rule_in_the_sql_and_in_the_models() -> None:
    created = create_tables(upgrade_sql())
    in_sql = {
        (
            table,
            m['column'],
            m['ref'],
            'c' if m['action'] == 'CASCADE' else 'n' if m['action'] else 'a',
        )
        for table, statement in created.items()
        for m in re.finditer(
            r'FOREIGN KEY \((?P<column>\w+)\) REFERENCES (?P<ref>\w+)\(\w+\)(?: ON DELETE (?P<action>CASCADE|SET NULL))?',
            statement,
        )
    }
    assert in_sql == plan.FOREIGN_KEYS
    in_models = {
        (
            table.name,
            fk.parent.name,
            fk.column.table.name,
            next(k for k, v in ON_DELETE.items() if v == fk.ondelete),
        )
        for table in (Base.metadata.tables[t] for t in plan.TABLES)
        for fk in table.foreign_keys
    }
    assert in_models == plan.FOREIGN_KEYS


def test_the_upgrade_creates_tables_and_policies_only() -> None:
    sql = upgrade_sql()
    assert 'ALTER TABLE' in sql
    assert re.findall(r'^(?:ALTER TABLE \w+ (?!ENABLE|FORCE)|DROP |INSERT )', sql, flags=re.M) == []


def test_the_downgrade_drops_the_tables_children_first() -> None:
    assert re.findall(r'^DROP TABLE (\w+);', downgrade_sql(), flags=re.M) == list(
        reversed(plan.CREATION_ORDER)
    )
    assert 'CREATE' not in downgrade_sql()


def test_every_new_table_is_in_the_table_use_list_and_the_photo_key_in_the_erasure_catalogue() -> (
    None
):
    from src.db.table_use import TABLE_USE

    assert plan.TABLES - set(TABLE_USE) == set()
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in plan.TABLES)
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('print_members', 'photo_key', 'cascade', 'photos') in reach
    # a document, its outputs and the entity and job it names hold no photo key: they go with the project or stay
    assert not {'print_documents', 'print_outputs'} & catalogue.tables()


INDEX_SQL = {
    'ix_print_documents_recent': (
        'CREATE INDEX ix_print_documents_recent ON print_documents (project_id, print_key DESC);'
    ),
    'ix_print_members_photo': 'CREATE INDEX ix_print_members_photo ON print_members (photo_key);',
    'ix_print_outputs_document': (
        'CREATE INDEX ix_print_outputs_document ON print_outputs (print_key, output_key DESC);'
    ),
    'ix_print_outputs_file': (
        'CREATE INDEX ix_print_outputs_file ON print_outputs (project_id, output_key) '
        "WHERE status = 'done' AND file_deleted_at IS NULL;"
    ),
    'ix_print_documents_source_entity_key': (
        'CREATE INDEX ix_print_documents_source_entity_key ON print_documents (source_entity_key) '
        'WHERE source_entity_key IS NOT NULL;'
    ),
    'ix_print_documents_job_id': (
        'CREATE INDEX ix_print_documents_job_id ON print_documents (job_id) '
        'WHERE job_id IS NOT NULL;'
    ),
    'ix_print_members_project_id': (
        'CREATE INDEX ix_print_members_project_id ON print_members (project_id);'
    ),
}


def test_the_indexes_are_exactly_the_planned_ones_and_partial_where_planned() -> None:
    sql = upgrade_sql()
    found = re.findall(r'^CREATE (?:UNIQUE )?INDEX (\w+) ON [^;]*;', sql, flags=re.M)
    assert sorted(found) == sorted(plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES)
    for match in re.finditer(r'^CREATE (?:UNIQUE )?INDEX (\w+) ON ([^;]*);', sql, flags=re.M):
        assert (' WHERE ' in match.group(2)) == (match.group(1) in plan.PARTIAL_INDEXES), (
            match.group(1)
        )


@pytest.mark.parametrize('name', sorted(INDEX_SQL))
def test_each_index_is_the_statement_of_the_interface(name: str) -> None:
    assert INDEX_SQL[name] in upgrade_sql()


def test_the_indexes_are_built_in_the_revisions_transaction_because_the_tables_are_new() -> None:
    assert 'CONCURRENTLY' not in upgrade_sql()
    assert 'DROP INDEX' not in downgrade_sql(), 'dropping a table drops its indexes'


def test_the_models_carry_the_same_indexes() -> None:
    found = {index.name for table in plan.TABLES for index in Base.metadata.tables[table].indexes}
    assert found == plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES
    for table in plan.TABLES:
        for index in Base.metadata.tables[table].indexes:
            partial = index.dialect_options['postgresql']['where'] is not None
            assert partial == (index.name in plan.PARTIAL_INDEXES), index.name
    recent = next(
        i
        for i in Base.metadata.tables['print_documents'].indexes
        if i.name == 'ix_print_documents_recent'
    )
    assert [str(e) for e in recent.expressions] == ['print_documents.project_id', 'print_key DESC']
    file_index = next(
        i
        for i in Base.metadata.tables['print_outputs'].indexes
        if i.name == 'ix_print_outputs_file'
    )
    assert str(file_index.dialect_options['postgresql']['where']) == (
        "status = 'done' AND file_deleted_at IS NULL"
    )
