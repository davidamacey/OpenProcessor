"""The text-search copies of schema ``txt`` in revision 0011, read as text with no database.

The expectations are 15a section 2.6 (X7, X25) and 15b section 8, revision 3.1. What only a server can
answer (that PostgreSQL accepts each body, the two-project matrix, ``prosrc`` against this file) is
owed to the wave run: ``tests/db/test_storage_schema_matches_plan.py``.
"""

from __future__ import annotations

import importlib
import io
import re

import pytest
import sqlalchemy as sa
from _live_txt_sql import live_statements
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db import roles
from src.db.migrations.schema_0011 import txt_search


REVISION = 'src.db.migrations.versions.0011_storage_indexes'
READERS = ('fragment_items', 'word_items', 'fuzzy_items', 'box_text_has', 'line_text_has')
WRITERS = ('put_box_text', 'put_line_text')
PURE = ('deletion_keys', 'lookalike_key')
"""The functions that touch no table: they are not definer functions and bind no project."""
DEFINERS = tuple(f.split('(')[0] for f in roles.TEXT_FUNCTIONS if not f.startswith(PURE))


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(REVISION), name)()
    return buffer.getvalue()


def _functions() -> dict[str, str]:
    found = {}
    for statement in live_statements('functions'):
        match = re.match(r'CREATE OR REPLACE FUNCTION txt\.(\w+)\(', statement)
        if match:
            found[match.group(1)] = statement
    return found


def test_every_part_runs_as_the_text_owner_and_gives_the_role_back() -> None:
    for part in txt_search.PARTS:
        statements = txt_search.statements(part)
        assert statements[0] == 'SET ROLE op_text_owner'
        assert statements[-1] == 'RESET ROLE'


def test_a_part_that_is_not_in_the_file_is_refused() -> None:
    with pytest.raises(ValueError, match='no part'):
        txt_search.statements('nothing')


def test_no_statement_binds_a_name_because_a_colon_in_a_body_is_not_a_parameter() -> None:
    every = [s for part in txt_search.PARTS for s in txt_search.statements(part)]
    every += [txt_search.BOOTSTRAP_SQL, txt_search.STRICT_SCOPE_PROJECT_SQL]
    every += [txt_search.BOUND_PROJECT_STRICT_SQL, *txt_search.DOWNGRADE_STATEMENTS]
    for statement in every:
        assert not sa.text(statement).compile().params, statement[:80]


def test_the_file_creates_the_functions_of_the_role_list_and_no_other() -> None:
    assert sorted(_functions()) == sorted(f.split('(')[0] for f in roles.TEXT_FUNCTIONS)
    assert len(roles.TEXT_FUNCTIONS) == 11


@pytest.mark.parametrize('name', DEFINERS)
def test_each_function_is_a_safe_security_definer(name: str) -> None:
    body = _functions()[name]
    assert 'SECURITY DEFINER' in body
    # CREATE FUNCTION, "Writing SECURITY DEFINER Functions Safely": pg_temp last
    assert 'SET search_path = pg_catalog, pg_temp' in body
    assert '#variable_conflict error' in body
    # the bound project is read before anything else, and raises when unbound
    assert 'v_project uuid := public.op_bound_project_strict()' in body


@pytest.mark.parametrize('name', DEFINERS)
def test_every_statement_on_a_copy_carries_the_project_clause(name: str) -> None:
    # the one barrier inside a definer function (15b section 8, "How isolation holds"): a body that lost
    # a clause would read or write every project's rows
    body = _functions()[name]
    sources = len(re.findall(r'(?:FROM|INTO|USING) txt\.item_(?:box|line)_text AS t', body))
    clauses = len(re.findall(r't\.project_id = v_project', body))
    assert sources >= 1
    assert clauses >= sources, (name, sources, clauses)


@pytest.mark.parametrize('name', READERS)
def test_a_reader_returns_keys_or_a_boolean_never_text(name: str) -> None:
    body = _functions()[name]
    returns = re.search(r'RETURNS (SETOF bigint|boolean)', body)
    assert returns, name
    assert 'RETURN QUERY SELECT t.item_key' in body or 'RETURN EXISTS' in body


@pytest.mark.parametrize('name', WRITERS)
def test_a_writer_takes_only_items_of_the_bound_project_by_two_clauses(name: str) -> None:
    body = _functions()[name]
    assert 'RETURNS integer' in body
    assert 'public.items AS i ON i.item_key = u.k AND i.project_id = v_project' in body
    assert 'cardinality(q_item_keys) > 10000' in body


def test_the_deletion_key_function_is_pure_and_the_two_edit_search_is_a_bound_definer() -> None:
    keys = _functions()['deletion_keys']
    assert 'IMMUTABLE' in keys
    assert 'PARALLEL SAFE' in keys
    assert 'SECURITY DEFINER' not in keys
    assert 'txt.item_' not in keys, 'a pure function reads no table'
    near = _functions()['near_folds']
    assert 'RETURNS SETOF text' in near
    # the GIN probe by one key at a time (an overlap of ~70 keys is priced as a scan of the table), then the
    # exact distance on each token of a matching row (the keys only over-select)
    assert 'unnest(v_keys) AS k(del_key)' in near
    assert 't.project_id = v_project AND t.del_keys @> ARRAY[k.del_key]' in near
    assert 'del_keys && v_keys' not in near
    assert 'public.levenshtein_less_equal(u.tok, q_key, q_max_edits) <= q_max_edits' in near
    assert 'q_max NOT BETWEEN 1 AND 10001' in near, 'the cap is the list cap plus one'
    assert 'q_max_edits NOT BETWEEN 1 AND 2' in near


def test_the_writer_keeps_the_keys_and_the_key_column_is_null_until_filled() -> None:
    put = _functions()['put_box_text']
    assert 'INSERT INTO txt.item_box_text AS t (item_key, project_id, folds, del_keys)' in put
    assert 'txt.deletion_keys(u.f, 2)' in put
    assert 'SET folds = EXCLUDED.folds, del_keys = EXCLUDED.del_keys' in put
    table = next(s for s in txt_search.statements('tables') if 'txt.item_box_text (' in s)
    assert re.search(r'del_keys text\[\]\s*\)', table), 'null means not yet filled (0058 backfill)'


def test_the_key_index_leads_with_the_project_like_the_trigram_index() -> None:
    index = next(s for s in txt_search.statements('indexes') if 'ix_item_box_text_del_keys' in s)
    assert 'USING gin (project_id, del_keys)' in index
    assert 'fastupdate = on, gin_pending_list_limit = 512' in index


def _revoked(statements: list[str]) -> list[str]:
    """The ``name(types)`` each ``REVOKE`` statement of the list names, in order."""
    out: list[str] = []
    for s in statements:
        if m := re.fullmatch(r'REVOKE ALL ON FUNCTION txt\.(.+) FROM PUBLIC', s):
            out.append(m.group(1))
        else:
            assert not s.startswith('REVOKE'), f'one function a statement: {s}'
    return out


def test_the_functions_are_revoked_from_public_and_never_granted_here() -> None:
    statements = live_statements('functions')
    # one statement a function, so a revision that adds a function runs its revoke and no other
    assert _revoked(statements) == list(roles.TEXT_FUNCTIONS)
    # the application role's name is configurable: roles.apply_grants gives its rights
    assert not any(
        s.startswith('GRANT') for part in txt_search.PARTS for s in txt_search.statements(part)
    )
    assert 'ALTER DEFAULT PRIVILEGES REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC' in statements


def test_the_copies_have_row_security_enabled_and_not_forced_and_nothing_for_the_app() -> None:
    tables = '\n'.join(txt_search.statements('tables'))
    for table in txt_search.TABLES:
        assert f'ALTER TABLE txt.{table} ENABLE ROW LEVEL SECURITY' in tables
        assert f'CREATE POLICY p_{table}_project ON txt.{table}' in tables
    assert 'FORCE' not in tables
    assert 'REVOKE ALL ON txt.item_box_text, txt.item_line_text FROM PUBLIC' in tables
    assert 'ON DELETE CASCADE' in tables


def test_the_trigram_indexes_lead_with_the_project_and_use_the_fast_pending_list() -> None:
    indexes = txt_search.statements('indexes')
    box = next(s for s in indexes if 'ix_item_box_text_trgm' in s)
    line = next(s for s in indexes if 'ix_item_line_text_trgm' in s)
    assert 'USING gin (project_id, folds public.gin_trgm_ops)' in box
    assert 'USING gin (project_id, words public.gin_trgm_ops)' in line
    for statement in (box, line):
        assert 'fastupdate = on, gin_pending_list_limit = 512' in statement


def test_the_bootstrap_check_names_the_role_the_schema_the_extension_and_the_set_right() -> None:
    check = txt_search.BOOTSTRAP_SQL
    assert check.count('RAISE EXCEPTION') == 5
    for piece in ('role op_text_owner', 'schema txt', 'btree_gin', 'SET ROLE op_text_owner'):
        assert piece in check, piece
    assert "pg_has_role(current_user, 'op_text_owner', 'SET')" in check


def test_the_scope_function_raises_on_an_empty_project_instead_of_returning_null() -> None:
    sql = txt_search.STRICT_SCOPE_PROJECT_SQL
    assert 'CREATE OR REPLACE FUNCTION op_scope_project()' in sql
    assert "RAISE EXCEPTION 'project_not_bound'" in sql
    assert 'nullif' not in sql
    # the deployment and core scopes still answer NULL and an unset scope still raises
    assert "WHEN 'deployment' THEN RETURN NULL" in sql
    assert "WHEN 'core'       THEN RETURN NULL" in sql
    assert "RAISE EXCEPTION 'scope_not_set'" in sql


def test_the_strict_function_refuses_every_scope_but_a_bound_project() -> None:
    sql = txt_search.BOUND_PROJECT_STRICT_SQL
    assert "RAISE EXCEPTION 'project_scope_required'" in sql
    assert "RAISE EXCEPTION 'project_not_bound'" in sql
    assert 'SET search_path = pg_catalog, pg_temp' in sql
    assert 'SECURITY DEFINER' not in sql


def test_the_upgrade_runs_the_check_the_scope_functions_the_grants_then_the_three_parts() -> None:
    upgrade = _render('upgrade')
    order = [
        upgrade.index("extname = 'btree_gin'"),
        upgrade.index('CREATE OR REPLACE FUNCTION op_scope_project()'),
        upgrade.index('CREATE FUNCTION op_bound_project_strict()'),
        upgrade.index('GRANT EXECUTE ON FUNCTION op_bound_project_strict() TO op_text_owner'),
        upgrade.index('GRANT REFERENCES (id) ON projects TO op_text_owner'),
        upgrade.index('CREATE TABLE IF NOT EXISTS txt.item_box_text'),
        upgrade.index('CREATE INDEX IF NOT EXISTS ix_item_box_text_trgm'),
        upgrade.index('CREATE OR REPLACE FUNCTION txt.fragment_items'),
    ]
    assert order == sorted(order)
    assert 'GRANT EXECUTE ON FUNCTION op_bound_project_strict() TO op_app' not in upgrade


def test_the_downgrade_removes_every_object_the_upgrade_made_in_txt_and_keeps_the_schema() -> None:
    downgrade = _render('downgrade')
    # the list v0.7.0 shipped, frozen in the revision: 0081 added ``lookalike_key`` and its downgrade drops it
    released = [f for f in roles.TEXT_FUNCTIONS if not f.startswith('lookalike_key')]
    assert len(released) == len(roles.TEXT_FUNCTIONS) - 1
    for function in released:
        assert f'DROP FUNCTION IF EXISTS txt.{function}' in downgrade
    assert 'lookalike_key' not in downgrade
    assert 'DROP TABLE IF EXISTS txt.item_line_text, txt.item_box_text' in downgrade
    assert 'DROP FUNCTION op_bound_project_strict()' in downgrade
    assert 'DROP SCHEMA' not in downgrade
    # the scope function goes back to the one of 0001 (an empty project id returns NULL)
    assert 'nullif(current_setting' in txt_search.LEGACY_SCOPE_PROJECT_SQL
