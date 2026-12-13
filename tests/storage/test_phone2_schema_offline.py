"""Revision 0048_phone_features rendered to SQL with no database, against chapter 17 INTERFACE section 4.

The expectations are written here and in ``tests/db/_phone2_plan.py`` from the interface, never read from the
migration or the models. What only a server can answer (that the SQL runs, that T8 marks on a changed kind, that the
policies refuse, that the definer function reads what S3 lists) is in ``tests/phone/test_phone2_schema.py``,
``tests/db/test_migrations.py`` and ``tests/db/test_phone2_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import importlib
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import _camera_clock_plan as camera_clock
import _phone2_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
import pytest
from _schema_head import HEAD
from _storage_render import _render, create_table_columns, create_tables, statements
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.db.base import Base
from src.db.schema_check import code_head


if TYPE_CHECKING:
    from types import ModuleType


MODULE = 'src.db.migrations.versions.0048_phone_features'
VERSIONS = Path('src/db/migrations/versions')
CREATION_ORDER = ('phone_hints', 'memory_title_drafts')
POLICY = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'
SHARED_MARKS = 'op_phone_shared_marks(bigint, xid8, bigint, bigint, xid8, integer)'


def _module() -> ModuleType:
    return importlib.import_module(MODULE)


@cache
def upgrade_sql() -> str:
    return _render(_module().upgrade)


@cache
def downgrade_sql() -> str:
    return _render(_module().downgrade)


def _function(sql: str, name: str) -> str:
    found = re.search(
        rf'CREATE (?:OR REPLACE )?FUNCTION public\.{name}\(.*?END \$(\w*)\$', sql, flags=re.S
    )
    assert found, name
    return found.group(0)


def test_the_revision_chains_on_the_head_it_was_written_against_and_is_the_one_head() -> None:
    module = _module()
    assert module.revision == '0048_phone_features'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision == '0047_colour_strengths'
    assert module.down_revision in named
    assert code_head() == HEAD
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_the_two_tables_are_created_in_order_with_the_planned_columns_and_keys() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(CREATION_ORDER)
    for table, columns in plan.COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table
    assert 'CONSTRAINT pk_phone_hints PRIMARY KEY (photo_key, kind)' in created['phone_hints']
    assert (
        'CONSTRAINT pk_memory_title_drafts PRIMARY KEY (memory_entity_key)'
        in created['memory_title_drafts']
    ), 'one live draft per memory'


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in plan.COLUMNS.items():
        assert [c.name for c in Base.metadata.tables[table].columns] == list(columns), table
    capture = [c.name for c in Base.metadata.tables['photo_capture'].columns]
    # revision 0048 appended it; only revision 0088's digest column comes after
    assert capture[capture.index('hdr_kind') :] == [
        'hdr_kind',
        *camera_clock.ADDED_COLUMNS['photo_capture'],
    ]


def test_hints_and_drafts_go_with_their_photo_and_memory_and_keep_their_row_when_the_phone_goes() -> (
    None
):
    created = create_tables(upgrade_sql())
    for table, subject, parent, key in (
        ('phone_hints', 'photo_key', 'photos', 'photo_key'),
        ('memory_title_drafts', 'memory_entity_key', 'entities', 'entity_key'),
    ):
        assert (
            f'FOREIGN KEY ({subject}) REFERENCES {parent}({key}) ON DELETE CASCADE'
            in created[table]
        )
        assert (
            'FOREIGN KEY (device_key) REFERENCES phone_devices(device_key) ON DELETE SET NULL'
            in created[table]
        )
        assert 'device_key bigint NULL' in created[table]


def test_the_kinds_the_states_and_the_bounds_are_closed_by_checks() -> None:
    created = create_tables(upgrade_sql())
    hints = created['phone_hints']
    assert "CHECK (kind IN ('text', 'labels', 'quality', 'aesthetics'))" in hints
    assert "CHECK (jsonb_typeof(payload) = 'object')" in hints
    # the request holds the payload to 32,768 bytes of compact JSON; jsonb prints spaces, so the table allows twice
    assert 'CHECK (octet_length(payload::text) <= 65536)' in hints
    drafts = created['memory_title_drafts']
    assert "CHECK (state IN ('offered', 'used', 'dismissed'))" in drafts
    assert 'CHECK (char_length(draft) BETWEEN 1 AND 80)' in drafts
    assert 'facts_revision bigint NOT NULL' in drafts


def test_the_hdr_kind_is_a_nullable_column_with_a_closed_list_and_no_default() -> None:
    sql = upgrade_sql()
    assert 'ALTER TABLE photo_capture ADD COLUMN hdr_kind text NULL;' in sql
    assert (
        'ALTER TABLE photo_capture ADD CONSTRAINT ck_photo_capture_hdr_kind '
        "CHECK (hdr_kind IS NULL OR hdr_kind IN ('none', 'gain_map', 'pq', 'hlg'));"
    ) in sql
    assert 'DROP COLUMN hdr_kind;' in downgrade_sql()


def test_the_checkpoint_kinds_widen_to_the_two_shared_feeds_and_the_marks_do_not() -> None:
    sql = upgrade_sql()
    assert (
        'ALTER TABLE phone_sync_checkpoints DROP CONSTRAINT ck_phone_sync_checkpoints_kind;' in sql
    )
    assert (
        'ALTER TABLE phone_sync_checkpoints ADD CONSTRAINT ck_phone_sync_checkpoints_kind '
        'CHECK (kind IN (1, 2, 3, 4, 5));'
    ) in sql
    assert 'ALTER TABLE phone_sync_marks' not in sql, (
        'a mark keeps kinds 1 to 3: a shared album is read from the marks of its own library'
    )
    assert (
        'ALTER TABLE phone_sync_checkpoints ADD CONSTRAINT ck_phone_sync_checkpoints_kind '
        'CHECK (kind IN (1, 2, 3)) NOT VALID;'
    ) in downgrade_sql()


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


def test_the_four_foreign_key_indexes_are_the_only_indexes_and_the_device_ones_are_partial() -> (
    None
):
    sql = upgrade_sql()
    built = set(re.findall(r'^CREATE INDEX (\w+) ', sql, flags=re.M))
    assert built == plan.PLAIN_INDEXES | plan.PARTIAL_INDEXES
    for table in CREATION_ORDER:
        assert f'CREATE INDEX ix_{table}_project_id ON {table} (project_id);' in sql
        assert (
            f'CREATE INDEX ix_{table}_device_key ON {table} (device_key) WHERE device_key IS NOT NULL;'
            in sql
        )


def test_the_models_carry_the_same_indexes_and_checks() -> None:
    for table in CREATION_ORDER:
        names = {i.name for i in Base.metadata.tables[table].indexes}
        assert names == {f'ix_{table}_project_id', f'ix_{table}_device_key'}
    checks = {
        c.name
        for t in (*CREATION_ORDER, 'photo_capture')
        for c in Base.metadata.tables[t].constraints
        if isinstance(c.name, str) and c.name.startswith('ck_')
    }
    assert checks >= plan.NAMED_CHECKS


def test_t8_is_replaced_not_recreated_and_compares_the_hdr_kind_beside_the_old_columns() -> None:
    sql = upgrade_sql()
    assert 'CREATE TRIGGER' not in sql, 'the one trigger on photo_capture is revision 0039 s'
    function = _function(sql, 'phone_marks_photo_capture')
    assert function.startswith('CREATE OR REPLACE FUNCTION public.phone_marks_photo_capture()')
    compared = re.search(r'WHERE ROW\((.*?)\) IS DISTINCT FROM ROW\((.*?)\)', function)
    assert compared
    new = [c.removeprefix('n.') for c in compared.group(1).split(', ')]
    assert new == [
        'taken_local', 'taken_utc', 'offset_minutes', 'has_location', 'lat', 'lon', 'projection',
        'hdr_kind',
    ]  # fmt: skip
    assert compared.group(2).split(', ') == [f'o.{c}' for c in new]


def test_the_downgrade_puts_t8_back_without_the_column_before_the_column_goes() -> None:
    down = downgrade_sql()
    function = _function(down, 'phone_marks_photo_capture')
    assert 'hdr_kind' not in function
    assert 'n.projection) IS DISTINCT FROM' in function
    assert down.index('phone_marks_photo_capture') < down.index('DROP COLUMN hdr_kind')


def test_the_shared_marks_function_is_a_definer_with_a_fixed_search_path_and_no_public_execute() -> (
    None
):
    sql = upgrade_sql()
    function = _function(sql, 'op_phone_shared_marks')
    assert 'LANGUAGE plpgsql STABLE SECURITY DEFINER' in function
    assert 'SET search_path = pg_catalog, pg_temp' in function
    assert f'REVOKE EXECUTE ON FUNCTION public.{SHARED_MARKS} FROM PUBLIC;' in sql
    assert f'DROP FUNCTION public.{SHARED_MARKS};' in downgrade_sql()


def test_the_shared_marks_function_answers_only_the_system_actor_in_deployment_scope() -> None:
    body = upgrade_sql()[upgrade_sql().index('FUNCTION public.op_phone_shared_marks') :]
    assert 'public.op_scope_is_deployment() AND public.op_actor_is_system()' in body
    assert "RAISE EXCEPTION 'actor_not_set' USING ERRCODE = 'insufficient_privilege'" in body


def test_the_shared_marks_function_judges_each_share_by_the_one_role_rule_and_orders_globally() -> (
    None
):
    sql = upgrade_sql()
    body = sql[sql.index('FUNCTION public.op_phone_shared_marks') :]
    assert 'public.op_share_role(s.share_key, wanted_user) IS NOT NULL' in body
    assert 'g.grantee_user_key = wanted_user' in body
    assert 'gm.user_key = wanted_user' in body
    assert 'm.kind IN (2, 3)' in body
    assert 'm.sync_xid >= after_xid' in body
    assert (
        'm.sync_xid > after_xid OR m.key1 > after_key1 OR (m.key1 = after_key1 AND m.key2 > after_key2)'
        in body
    ), (
        'the keyset the leakproof hook asks for, equal to the row comparison (xid, key1, key2) > cursor'
    )
    assert 'm.sync_xid < horizon' in body, 'the strict bound of the feed page (phone_sync S1)'
    assert 'ORDER BY m.sync_xid, m.key1, m.key2\n  LIMIT page_size' in body


def test_the_catalogue_names_both_new_tables_and_each_has_its_use() -> None:
    from src.db.table_use import TABLE_USE
    from src.services.erasure import catalogue

    reach = {(e.table, e.column, e.reach, e.via) for e in catalogue.CATALOGUE}
    assert ('phone_hints', 'photo_key', 'cascade', 'photos') in reach
    assert ('memory_title_drafts', 'memory_entity_key', 'cascade', 'entities') in reach
    assert set(CREATION_ORDER) <= set(TABLE_USE)
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in CREATION_ORDER)


def test_the_audit_kinds_gain_device_connected_and_the_downgrade_restores_the_old_list_not_valid() -> (
    None
):
    up = [s for s in statements(upgrade_sql()) if 'ck_audit_events_kind' in s]
    assert len(up) == 2
    assert "'device_connected', 'device_forgotten'" in up[1]
    down = [s for s in statements(downgrade_sql()) if 'ck_audit_events_kind' in s]
    assert len(down) == 2
    assert down[1].endswith('NOT VALID;')
    assert "'device_connected'" not in down[1]
    assert "'device_forgotten'" in down[1]
    assert downgrade_sql().index('ck_audit_events_kind') < downgrade_sql().index(
        'DROP COLUMN hdr_kind'
    )
