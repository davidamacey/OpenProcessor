"""Revision 0039_phone_sync rendered to SQL with no database, against chapter 16 INTERFACE section 4.

The expectations are written here from the interface, never read from the migration or the models. What
only a server can answer (that the SQL runs, that the triggers mark what they should, that the policies
refuse, that the models equal the database) is in ``tests/phone/test_sync_marks.py``,
``tests/db/test_migrations.py`` and ``tests/db/test_phone_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import importlib
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _storage_render import _render, create_table_columns, create_tables, statements
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.db.base import Base
from src.db.schema_check import code_head


if TYPE_CHECKING:
    from types import ModuleType


MODULE = 'src.db.migrations.versions.0039_phone_sync'
VERSIONS = Path('src/db/migrations/versions')
BASE_HEAD = '0037b_library_video_cutover'
"""The head of ``int/ch16`` when lane B16 started; the plan's ``0038_sharing`` joins later."""

COLUMNS: dict[str, tuple[str, ...]] = {
    'phone_devices': (
        'device_key', 'project_id', 'device_id', 'credential_ref', 'name', 'platform', 'os_version',
        'app_version', 'created_at', 'last_seen_at', 'last_backup_at', 'backed_up', 'waiting', 'failed',
        'last_error', 'settings',
    ),
    'phone_sync_checkpoints': (
        'device_key', 'project_id', 'kind', 'ack_xid', 'ack_key1', 'ack_key2', 'updated_at',
    ),
    'phone_sync_marks': (
        'project_id', 'kind', 'key1', 'key2', 'wire1', 'wire2', 'deleted', 'sync_xid',
    ),
    'phone_connect_codes': (
        'code_sha256', 'user_key', 'project_id', 'device_name', 'platform', 'challenge', 'state',
        'expires_at', 'used_at',
    ),
    'phone_sync_floors': ('project_id', 'pruned_below'),
}  # fmt: skip
CREATION_ORDER = (
    'phone_devices',
    'phone_sync_checkpoints',
    'phone_sync_marks',
    'phone_connect_codes',
    'phone_sync_floors',
)
PRIMARY_KEYS = {
    'phone_devices': 'device_key',
    'phone_sync_checkpoints': 'device_key, kind',
    'phone_sync_marks': 'project_id, kind, key1, key2',
    'phone_connect_codes': 'code_sha256',
    'phone_sync_floors': 'project_id',
}
POLICY = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'


def _module() -> ModuleType:
    return importlib.import_module(MODULE)


@cache
def upgrade_sql() -> str:
    return _render(_module().upgrade)


@cache
def downgrade_sql() -> str:
    return _render(_module().downgrade)


def test_the_revision_chains_on_the_head_it_was_read_against_and_is_the_one_head() -> None:
    module = _module()
    assert module.revision == '0039_phone_sync'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision == BASE_HEAD
    assert module.down_revision in named
    assert code_head() == module.revision
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_the_five_tables_are_created_in_order_with_the_planned_columns_and_keys() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(CREATION_ORDER)
    for table, columns in COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table
        assert f'CONSTRAINT pk_{table} PRIMARY KEY ({PRIMARY_KEYS[table]})' in created[table]


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table


def test_a_device_is_one_per_library_and_device_id_and_names_a_closed_platform() -> None:
    devices = create_tables(upgrade_sql())['phone_devices']
    assert 'CONSTRAINT uq_phone_devices_device_id UNIQUE (project_id, device_id)' in devices
    assert "CHECK (platform IN ('ios', 'android'))" in devices
    assert 'CHECK (last_error IS NULL OR char_length(last_error) <= 500)' in devices
    assert 'device_key bigint GENERATED ALWAYS AS IDENTITY' in devices


def test_a_mark_has_no_foreign_key_to_its_subject_and_takes_its_transaction_id() -> None:
    marks = create_tables(upgrade_sql())['phone_sync_marks']
    assert 'sync_xid xid8 NOT NULL DEFAULT pg_current_xact_id()' in marks
    assert 'key2 bigint NOT NULL DEFAULT 0' in marks
    references = re.findall(r'REFERENCES (\w+)', marks)
    assert references == ['projects'], 'a mark outlives its photo, album or membership'
    assert 'CHECK (kind IN (1, 2, 3))' in marks


def test_a_checkpoint_follows_its_device_and_a_code_holds_only_a_hash() -> None:
    created = create_tables(upgrade_sql())
    assert re.search(
        r'FOREIGN KEY \(device_key\) REFERENCES phone_devices\(device_key\) ON DELETE CASCADE',
        created['phone_sync_checkpoints'],
    )
    assert 'ack_xid xid8 NOT NULL' in created['phone_sync_checkpoints']
    codes = created['phone_connect_codes']
    assert 'CHECK (octet_length(code_sha256) = 32)' in codes
    assert 'CHECK (char_length(challenge) = 43)' in codes
    assert 'CHECK (char_length(device_name) BETWEEN 1 AND 80)' in codes
    assert 'pruned_below xid8 NOT NULL' in created['phone_sync_floors']


@pytest.mark.parametrize('table', CREATION_ORDER)
def test_each_table_is_closed_by_forced_row_level_security(table: str) -> None:
    sql = upgrade_sql()
    assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;' in sql
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY;' in sql
    policy = re.search(
        rf'CREATE POLICY p_{table}_project ON {table} FOR ALL USING \((.*?)\) WITH CHECK \((.*?)\);',
        sql,
    )
    assert policy
    assert policy.group(1) == policy.group(2) == POLICY


def test_the_import_kinds_gain_phone_and_the_downgrade_restores_the_old_list_not_valid() -> None:
    up = [s for s in statements(upgrade_sql()) if 'ck_library_import_items_source_kind' in s]
    assert up == [
        'ALTER TABLE library_import_items DROP CONSTRAINT ck_library_import_items_source_kind;',
        (
            'ALTER TABLE library_import_items ADD CONSTRAINT ck_library_import_items_source_kind '
            "CHECK (source_kind IN ('takeout', 'immich', 'apple_photos', 'phone'));"
        ),
    ]
    down = [s for s in statements(downgrade_sql()) if 'ck_library_import_items_source_kind' in s]
    assert down == [
        'ALTER TABLE library_import_items DROP CONSTRAINT ck_library_import_items_source_kind;',
        (
            'ALTER TABLE library_import_items ADD CONSTRAINT ck_library_import_items_source_kind '
            "CHECK (source_kind IN ('takeout', 'immich', 'apple_photos')) NOT VALID;"
        ),
    ]


def test_the_model_import_kinds_end_with_phone() -> None:
    from src.db.models.library_complete import IMPORT_SOURCE_KINDS

    assert IMPORT_SOURCE_KINDS == ('takeout', 'immich', 'apple_photos', 'phone')


def test_the_downgrade_drops_the_five_tables_in_reverse_order() -> None:
    dropped = re.findall(r'^DROP TABLE (\w+);', downgrade_sql(), flags=re.M)
    assert dropped == list(reversed(CREATION_ORDER))


# --- step 2: the marking triggers and their backfill (INTERFACE section 4, T1 to T10) ----------------

TRIGGERS: set[tuple[str, str]] = {
    # T1
    ('photo_state', 'INSERT'), ('photo_state', 'UPDATE'),
    # T2
    ('photos', 'DELETE'),
    # T3
    ('photo_exclusions', 'INSERT'), ('photo_exclusions', 'UPDATE'), ('photo_exclusions', 'DELETE'),
    # T4 (and the faces a face_state DELETE can no longer join to)
    ('face_state', 'INSERT'), ('face_state', 'UPDATE'), ('face_state', 'DELETE'),
    ('faces', 'INSERT'), ('faces', 'DELETE'),
    # T5
    ('entity_state', 'INSERT'), ('entity_state', 'UPDATE'), ('entities', 'DELETE'),
    # T6
    ('membership_state', 'INSERT'), ('membership_state', 'UPDATE'), ('membership_state', 'DELETE'),
    # T7
    ('photo_derivatives', 'INSERT'), ('photo_derivatives', 'UPDATE'),
    ('library_videos', 'INSERT'), ('library_videos', 'UPDATE'),
    # T8
    ('photo_capture', 'INSERT'), ('photo_capture', 'UPDATE'),
    ('photo_places', 'INSERT'), ('photo_places', 'UPDATE'), ('photo_places', 'DELETE'),
    ('photo_files', 'INSERT'), ('photo_files', 'UPDATE'), ('photo_files', 'DELETE'),
    # T9
    ('analysis_ledger', 'INSERT'), ('analysis_ledger', 'UPDATE'),
    # T10
    ('exclusion_candidates', 'INSERT'), ('exclusion_candidates', 'UPDATE'),
    ('exclusion_candidates', 'DELETE'),
    ('item_state', 'INSERT'), ('item_state', 'UPDATE'), ('item_state', 'DELETE'),
    ('photo_search', 'INSERT'), ('photo_search', 'UPDATE'), ('photo_search', 'DELETE'),
}  # fmt: skip
_TRIGGER = re.compile(
    r'CREATE TRIGGER (\w+) AFTER (INSERT|UPDATE|DELETE) ON (\w+) (REFERENCING .+?) '
    r'FOR EACH STATEMENT EXECUTE FUNCTION public\.(\w+)\(\);'
)
_REFERENCING = {
    'INSERT': 'REFERENCING NEW TABLE AS new_rows',
    'UPDATE': 'REFERENCING OLD TABLE AS old_rows NEW TABLE AS new_rows',
    'DELETE': 'REFERENCING OLD TABLE AS old_rows',
}


def test_one_statement_trigger_per_table_and_event_with_its_transition_tables() -> None:
    found = _TRIGGER.findall(upgrade_sql())
    assert {(table, event) for _name, event, table, _ref, _fn in found} == TRIGGERS
    assert len(found) == len(TRIGGERS), 'one event per trigger'
    for name, event, table, referencing, function in found:
        assert referencing == _REFERENCING[event], (table, event)
        assert name == f'phone_marks_{event.lower()}'
        assert function == f'phone_marks_{table}'
    assert 'TRUNCATE ON' not in upgrade_sql()


def test_each_function_writes_the_marks_as_its_definer_with_a_fixed_search_path() -> None:
    functions = re.findall(
        r'CREATE FUNCTION public\.(phone_marks_\w+)\(\) RETURNS trigger\s+LANGUAGE plpgsql '
        r'SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS',
        upgrade_sql(),
    )
    assert set(functions) == {f'phone_marks_{table}' for table, _ in TRIGGERS}
    assert len(functions) == len(set(functions))


def test_a_mark_is_upserted_to_the_writing_transaction() -> None:
    sql = upgrade_sql()
    upserts = re.findall(
        r'ON CONFLICT \(project_id, kind, key1, key2\) DO UPDATE SET (sync_xid = pg_current_xact_id\(\), '
        r'deleted = EXCLUDED\.deleted);',
        sql,
    )
    assert upserts
    assert 'ON CONFLICT (project_id, kind, key1, key2) DO NOTHING' not in sql


def test_t1_compares_the_served_and_visibility_columns_only() -> None:
    function = re.search(
        r'CREATE FUNCTION public\.phone_marks_photo_state\(\).*?END \$\$', upgrade_sql(), flags=re.S
    )
    assert function
    compared = re.search(r'WHERE ROW\((.*?)\) IS DISTINCT FROM ROW\((.*?)\)', function.group(0))
    assert compared
    assert compared.group(1).split(', ') == [
        f'n.{c}'
        for c in (
            'taken_local', 'taken_utc', 'favourite', 'pick', 'hidden', 'archived', 'trashed_at',
            'title', 'caption', 'stack_pick_group', 'lat', 'lon', 'media_kind', 'locked',
        )
    ]  # fmt: skip
    assert 'updated_at' not in function.group(0)
    assert 'revision' not in function.group(0)


def test_the_backfill_marks_photos_albums_and_members_after_every_trigger_is_made() -> None:
    sql = upgrade_sql()
    last_trigger = max(m.end() for m in re.finditer(r'CREATE TRIGGER ', sql))
    backfill = [m.start() for m in re.finditer(r'^INSERT INTO phone_sync_marks ', sql, flags=re.M)]
    assert len(backfill) == 3
    assert min(backfill) > last_trigger


def test_the_downgrade_drops_every_trigger_and_function_before_the_tables() -> None:
    sql = downgrade_sql()
    dropped = set(re.findall(r'^DROP TRIGGER phone_marks_(\w+) ON (\w+);', sql, flags=re.M))
    assert {(t, e.lower()) for t, e in TRIGGERS} == {(t, e) for e, t in dropped}
    first_table = sql.index('DROP TABLE ')
    assert sql.rindex('DROP FUNCTION public.phone_marks_') < first_table


# --- step 3: the indexes, each with its statement --------------------------------------------------------

INDEXES = {
    'ix_phone_sync_marks_feed': (
        'CREATE INDEX ix_phone_sync_marks_feed ON phone_sync_marks (project_id, kind, sync_xid, key1, key2);'
    ),
    'ix_phone_sync_marks_pruned': (
        'CREATE INDEX ix_phone_sync_marks_pruned ON phone_sync_marks (project_id, sync_xid) WHERE deleted;'
    ),
    'ix_phone_sync_marks_member_photo': (
        'CREATE INDEX ix_phone_sync_marks_member_photo ON phone_sync_marks (project_id, key2) '
        'WHERE kind = 3;'
    ),
    'ix_phone_devices_seen': (
        'CREATE INDEX ix_phone_devices_seen ON phone_devices '
        '(project_id, last_seen_at DESC, device_key DESC);'
    ),
}


def test_the_four_planned_indexes_are_built_after_the_backfill() -> None:
    sql = upgrade_sql()
    last_backfill = max(
        m.end() for m in re.finditer(r'^INSERT INTO phone_sync_marks ', sql, flags=re.M)
    )
    for name, statement in INDEXES.items():
        assert statement in sql, name
        assert sql.index(statement) > last_backfill, name


def test_the_models_carry_the_same_indexes() -> None:
    def spec(table: str, name: str) -> tuple[list[str], str | None]:
        index = next(i for i in Base.metadata.tables[table].indexes if i.name == name)
        where = index.dialect_options['postgresql']['where']
        return [
            getattr(e, 'name', str(e)) for e in index.expressions
        ], None if where is None else str(where)

    assert spec('phone_sync_marks', 'ix_phone_sync_marks_feed') == (
        ['project_id', 'kind', 'sync_xid', 'key1', 'key2'],
        None,
    )
    assert spec('phone_sync_marks', 'ix_phone_sync_marks_pruned') == (
        ['project_id', 'sync_xid'],
        'deleted',
    )
    assert spec('phone_sync_marks', 'ix_phone_sync_marks_member_photo') == (
        ['project_id', 'key2'],
        'kind = 3',
    )
    assert spec('phone_devices', 'ix_phone_devices_seen') == (
        ['project_id', 'last_seen_at DESC', 'device_key DESC'],
        None,
    )


def test_the_catalogue_names_the_tombstones_and_every_table_has_its_use() -> None:
    from src.db.table_use import TABLE_USE
    from src.services.erasure import catalogue

    tombstones = [e for e in catalogue.CATALOGUE if e.table == 'phone_sync_marks']
    assert [(e.column, e.reach, e.via) for e in tombstones] == [('key1', 'explicit', 'photos')]
    assert set(CREATION_ORDER) <= set(TABLE_USE)
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in CREATION_ORDER)
