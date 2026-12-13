"""Revision 0026_memories_calendar rendered to SQL with no database, against the hand-written plan.

The expectations are in ``tests/db/_memories8_plan.py`` (written from INTERFACE section 3 of chapter 8), never
read from the models or the migration. What only a server can answer (that the SQL runs, that the policies
refuse, that the models equal the database) is in ``tests/db/test_migrations.py``, ``test_schema_matches_plan.py``
and ``test_memories8_schema.py``.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _library9_plan as chapter9
import _memories8_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import _memory_event_plan as event_plan
import pytest
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.db.base import Base
from src.db.models.gallery import COLLECTION_WORDS, COLLECTION_WORDS_WHERE
from src.db.schema_check import code_head
from src.db.search_config import SEARCH_CONFIG
from src.services.erasure import catalogue


MODULE = 'src.db.migrations.versions.0026_memories_calendar'
VERSIONS = Path('src/db/migrations/versions')
BASE_HEAD = '0025_gpu_devices_by_host'


def _render(module_name: str, name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(module_name), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return _render(MODULE, 'upgrade')


@cache
def downgrade_sql() -> str:
    return _render(MODULE, 'downgrade')


def test_the_revision_chains_on_the_head_it_was_written_against_and_is_the_one_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0026_memories_calendar'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert module.down_revision == BASE_HEAD
    assert code_head() == HEAD
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_every_planned_table_is_created_once_in_dependency_order_with_its_columns() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(plan.CREATION_ORDER)
    assert set(plan.CREATION_ORDER) == plan.TABLES
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in plan.COLUMNS.items():
        later = chapter9.ADDED_COLUMNS.get(table, ())  # 0031 appends to person_details
        assert [c.name for c in Base.metadata.tables[table].columns] == [*columns, *later], table
    for table, added in plan.ADDED_COLUMNS.items():
        names = [
            c.name
            for c in Base.metadata.tables[table].columns
            if c.name not in event_plan.ADDED_COLUMNS.get(table, ())  # revision 0029's
            and c.name not in chapter9.ADDED_COLUMNS.get(table, ())  # and 0031's
        ]
        assert names[-len(added) :] == list(added), table


def test_the_existing_tables_gain_exactly_the_planned_columns_with_constant_defaults() -> None:
    sql = upgrade_sql()
    added: dict[str, list[str]] = {}
    for table, body in re.findall(r'^ALTER TABLE (\w+) (ADD COLUMN [^;]*);', sql, flags=re.M):
        added.setdefault(table, []).extend(re.findall(r'ADD COLUMN (\w+) ', body))
    assert {t: tuple(c) for t, c in added.items()} == plan.ADDED_COLUMNS
    defaults = re.findall(r'DEFAULT ([^,;]*)', ' '.join(re.findall(r'ADD COLUMN [^;]*', sql)))
    assert sorted(defaults) == sorted(["'ready'", '0', "'saved'", "'sync'"])
    assert 'DROP COLUMN' not in sql


@pytest.mark.parametrize('table', sorted(plan.TABLES))
def test_each_new_table_is_closed_by_forced_row_level_security(table: str) -> None:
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


def test_no_policy_is_made_for_any_other_table() -> None:
    assert sorted(re.findall(r'CREATE POLICY p_(\w+)_project', upgrade_sql())) == sorted(
        plan.TABLES
    )


def _check_list(sql: str, table: str, name: str) -> tuple[str, ...]:
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\)', sql
    )
    assert len(found) == 1, (table, name)
    return tuple(re.findall(r"'([^']*)'", found[0]))


# values later revisions added to a closed list of 0026 (the revision's own render keeps the old list): 0031 the
# automation document, 0090 the export template
LATER_CONFIG_VALUES = {'config_documents': ('library_automation', 'export_template')}
# the kinds revision 0051 adds to the list this revision reads from the model
LATER_RENDERED = {'memory_details': ('group', 'last_seen')}


@pytest.mark.parametrize(('table', 'name'), sorted(plan.CLOSED_LISTS))
def test_each_widened_closed_list_is_the_plans_and_the_models(table: str, name: str) -> None:
    from src.db.models.config import CONFIG_KINDS
    from src.db.models.library import SMART_ALBUM_KINDS
    from src.db.models.library_advanced import MEMORY_KINDS

    models = {
        'memory_details': MEMORY_KINDS,
        'smart_albums': SMART_ALBUM_KINDS,
        'config_documents': CONFIG_KINDS,
    }
    expected = plan.CLOSED_LISTS[table, name]
    # 0026 reads the model's list of memory kinds, so 0051's two kinds are in its render
    assert _check_list(upgrade_sql(), table, name) == (*expected, *LATER_RENDERED.get(table, ()))
    assert models[table] == (
        *expected,
        *LATER_CONFIG_VALUES.get(table, ()),
        *LATER_RENDERED.get(table, ()),
    )


@pytest.mark.parametrize(('table', 'name'), sorted(plan.COLUMN_CHECKS))
def test_each_check_beside_a_new_column_is_the_plans(table: str, name: str) -> None:
    expected = plan.COLUMN_CHECKS[table, name]
    found = re.findall(
        rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \((?:\w+ IS NULL OR )?\w+ IN \(([^)]*)\)\)',
        upgrade_sql(),
    )
    assert len(found) == 1
    assert tuple(re.findall(r"'([^']*)'", found[0])) == expected
    assert name in plan.NAMED_CHECKS


@pytest.mark.parametrize(('table', 'name'), sorted(plan.TABLE_CHECKS))
def test_each_check_inside_a_new_table_is_the_plans(table: str, name: str) -> None:
    expected = plan.TABLE_CHECKS[table, name]
    found = re.search(
        rf'CONSTRAINT {name} CHECK \(([^\n]*?)\),?\n', create_tables(upgrade_sql())[table]
    )
    assert found
    assert tuple(re.findall(r"'([^']*)'", found.group(1))) == expected
    assert name in plan.NAMED_CHECKS


def test_the_numeric_checks_are_the_interfaces() -> None:
    sql = upgrade_sql()
    person = create_tables(sql)['person_details']
    for check in (
        'birth_month IS NULL OR birth_month BETWEEN 1 AND 12',
        'birth_day IS NULL OR birth_day BETWEEN 1 AND 31',
        '(birth_month IS NULL) = (birth_day IS NULL)',
        'birth_year IS NULL OR birth_year BETWEEN 1850 AND 2200',
    ):
        assert f'CHECK ({check})' in person
    assert 'CHECK (note IS NULL OR char_length(note) <= 2000)' in sql
    assert 'CHECK (auto_album_min_photos IS NULL OR auto_album_min_photos >= 1)' in sql
    assert 'CHECK (auto_accept_min_score IS NULL OR auto_accept_min_score BETWEEN 0.5 AND 1)' in sql


def test_the_primary_keys_are_the_interfaces() -> None:
    created = create_tables(upgrade_sql())
    assert 'PRIMARY KEY (project_id, surfaced_on, entity_key)' in created['memory_surfaced']
    assert 'PRIMARY KEY (smart_album_key, photo_key)' in created['smart_album_overrides']
    assert 'PRIMARY KEY (photo_key)' in created['photo_exposure']
    assert 'PRIMARY KEY (entity_key)' in created['person_details']


def test_the_indexes_are_exactly_the_planned_ones_and_partial_where_planned() -> None:
    statements = re.findall(r'^CREATE (?:UNIQUE )?INDEX (\w+) ON [^;]*;', upgrade_sql(), flags=re.M)
    assert sorted(statements) == sorted(plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES)
    for match in re.finditer(
        r'^CREATE (?:UNIQUE )?INDEX (\w+) ON ([^;]*);', upgrade_sql(), flags=re.M
    ):
        assert (' WHERE ' in match.group(2)) == (match.group(1) in plan.PARTIAL_INDEXES), (
            match.group(1)
        )
    assert 'CONCURRENTLY' not in upgrade_sql()


def test_the_word_index_is_the_shared_expression_in_the_search_configuration_of_the_word_search() -> (
    None
):
    assert SEARCH_CONFIG == 'op_simple'
    assert COLLECTION_WORDS == (
        "to_tsvector('op_simple', (((coalesce(name, '') || ' ') || coalesce(description, '')) "
        "|| ' ') || coalesce(note, ''))"
    )
    assert COLLECTION_WORDS_WHERE == "kind IN ('event', 'trip', 'album', 'memory')"
    assert (
        f'CREATE INDEX ix_entity_state_words ON entity_state USING gin ({COLLECTION_WORDS}) '
        f'WHERE {COLLECTION_WORDS_WHERE};'
    ) in upgrade_sql()
    expressions = [
        i for i in Base.metadata.tables['entity_state'].indexes if i.name == 'ix_entity_state_words'
    ]
    assert len(expressions) == 1
    assert expressions[0].dialect_options['postgresql']['using'] == 'gin'


def test_the_smart_album_keys_are_the_idempotent_upsert_and_the_suggestion_list() -> None:
    sql = upgrade_sql()
    assert (
        'CREATE UNIQUE INDEX uq_smart_albums_calendar_event ON smart_albums '
        '(project_id, calendar_event_key) WHERE calendar_event_key IS NOT NULL;'
    ) in sql
    assert (
        'CREATE INDEX ix_smart_albums_state ON smart_albums (project_id, state, smart_album_key DESC);'
    ) in sql
    assert (
        'CONSTRAINT fk_smart_albums_calendar_event_key_calendar_events '
        'REFERENCES calendar_events(calendar_event_key) ON DELETE SET NULL'
    ) in sql


def test_the_birthday_and_surfacing_indexes_are_the_interfaces() -> None:
    sql = upgrade_sql()
    assert (
        'CREATE INDEX ix_person_details_birthday ON person_details '
        '(project_id, birth_month, birth_day) WHERE birth_month IS NOT NULL;'
    ) in sql
    assert (
        'CREATE INDEX ix_memory_surfaced_entity ON memory_surfaced (entity_key, surfaced_on DESC);'
    ) in sql


def test_the_foreign_keys_of_the_new_tables_cascade_from_the_photo_and_the_entity() -> None:
    created = create_tables(upgrade_sql())
    for table, column, ref in (
        ('person_details', 'entity_key', 'entities(entity_key)'),
        ('memory_surfaced', 'entity_key', 'entities(entity_key)'),
        ('photo_exposure', 'photo_key', 'photos(photo_key)'),
        ('smart_album_overrides', 'photo_key', 'photos(photo_key)'),
        ('smart_album_overrides', 'smart_album_key', 'smart_albums(smart_album_key)'),
    ):
        assert f'FOREIGN KEY ({column}) REFERENCES {ref} ON DELETE CASCADE' in created[table], table


def test_the_upgrade_seeds_the_two_claim_kinds_and_the_downgrade_removes_them() -> None:
    sql = upgrade_sql()
    insert = sql[sql.index('INSERT INTO claim_kinds') :].split(';')[0]
    for kind in plan.CLAIM_KINDS:
        assert f"'{kind}', 'entity', 'entity', false, false" in insert
    row = re.search(r'DELETE FROM claim_kinds WHERE kind IN \(([^)]*)\);', downgrade_sql())
    assert row
    assert tuple(re.findall(r"'([^']*)'", row.group(1))) == plan.CLAIM_KINDS


def test_the_downgrade_undoes_every_change_and_restores_the_old_lists_not_valid() -> None:
    sql = downgrade_sql()
    assert re.findall(r'^DROP TABLE (\w+);', sql, flags=re.M) == list(reversed(plan.CREATION_ORDER))
    dropped = {
        t: re.findall(r'DROP COLUMN (\w+)', body)
        for t, body in re.findall(r'^ALTER TABLE (\w+) (DROP COLUMN [^;]*);', sql, flags=re.M)
    }
    assert {t: tuple(c) for t, c in dropped.items()} == plan.ADDED_COLUMNS
    for (table, name), old in plan.PREVIOUS_LISTS.items():
        restored = re.search(
            rf'ALTER TABLE {table} ADD CONSTRAINT {name} CHECK \(\w+ IN \(([^)]*)\)\) NOT VALID;',
            sql,
        )
        assert restored, (table, name)
        assert tuple(re.findall(r"'([^']*)'", restored.group(1))) == old


def test_the_frozen_lists_keep_the_older_revisions_rendering_what_they_always_did() -> None:
    nineteen = _render('src.db.migrations.versions.0019_library', 'upgrade')
    albums = re.search(r'CONSTRAINT ck_smart_albums_kind CHECK \(kind IN \(([^)]*)\)\)', nineteen)
    assert albums
    assert re.findall(r"'([^']*)'", albums.group(1)) == ['smart_album', 'saved_search']
    twenty = _render('src.db.migrations.versions.0020_library_advanced', 'upgrade')
    kinds = re.search(r'CONSTRAINT ck_memory_details_kind CHECK \(kind IN \(([^)]*)\)\)', twenty)
    assert kinds
    assert not {'rediscover', 'tradition'} & set(re.findall(r"'([^']*)'", kinds.group(1)))
    config = re.search(
        r'ALTER TABLE config_documents ADD CONSTRAINT ck_config_documents_kind CHECK \(kind IN \(([^)]*)\)\)',
        twenty,
    )
    assert config
    assert 'memories_ranking' not in config.group(1)
    assert 'memories_profile' in config.group(1)


def test_every_new_table_is_in_the_erasure_catalogue_and_states_its_writer_and_reader() -> None:
    from src.db.table_use import TABLE_USE

    assert plan.TABLES - set(TABLE_USE) == set()
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in plan.TABLES)
    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('person_details', 'entity_key', 'cascade', 'entities') in reach
    assert ('memory_surfaced', 'entity_key', 'cascade', 'entities') in reach
    assert ('photo_exposure', 'photo_key', 'cascade', 'photos') in reach
    assert ('smart_album_overrides', 'photo_key', 'cascade', 'photos') in reach
    # a note is a column of entity_state, which an erased entity takes with it
    assert ('entity_state', 'entity_key', 'cascade', 'entities') in reach
