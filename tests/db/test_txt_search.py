"""The text-search copies of schema ``txt`` and their definer functions (pending the wave run: PostgreSQL 18).

15b section 8, revision 3.1, "How isolation holds": a two-project matrix over every function, the
refusals when no project is bound, the application role's lack of any right on the copies, and the
installed function text against ``src/db/sql/txt_search.sql``. Run as the application role, which is not
the owner of the copies and has ``NOBYPASSRLS``.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _live_txt_sql import live_statements
from _research_seed import make_project
from psycopg import errors

from src.db import roles
from src.db.migrations.schema_0011 import txt_search


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


@pytest.fixture(scope='module')
def world(pg: PgDatabase) -> dict[str, Any]:
    """Two projects with one item each; project A's item has box text and an OCR line."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        out: dict[str, Any] = {}
        for tag in ('a', 'b'):
            project = make_project(conn, f'txt-{tag}')
            photo = seed.photo(conn, project, f'p-{tag}')
            out[tag] = (project, seed.item(conn, project, photo, f'i-{tag}'))
    return out


def _app(pg: PgDatabase, project: uuid.UUID | None, scope: str = 'project') -> psycopg.Connection:
    conn = psycopg.connect(pg.conninfo('app'))
    conn.execute("SELECT set_config('op.scope', %s, true)", (scope,))
    conn.execute("SELECT set_config('op.project_id', %s, true)", (str(project or ''),))
    return conn


def _put(pg: PgDatabase, who: tuple[uuid.UUID, int], folds: str, words: str) -> None:
    with _app(pg, who[0]) as conn:
        assert conn.execute('SELECT txt.put_box_text(%s, %s)', ([who[1]], [folds])).fetchone() == (
            1,
        )
        assert conn.execute('SELECT txt.put_line_text(%s, %s)', ([who[1]], [words])).fetchone() == (
            1,
        )


def test_a_project_finds_its_own_text_and_never_another_projects(pg, world) -> None:
    _put(pg, world['a'], 'ab12cd 9xz', 'ab12cd 9xz')
    with _app(pg, world['a'][0]) as conn:
        assert conn.execute('SELECT * FROM txt.fragment_items(%s, 10)', ('12c',)).fetchall() == [
            (world['a'][1],)
        ]
        assert conn.execute('SELECT * FROM txt.word_items(%s, 10)', (['9xz'],)).fetchall() == [
            (world['a'][1],)
        ]
        assert conn.execute(
            'SELECT txt.box_text_has(%s, %s)', (world['a'][1], '12c')
        ).fetchone() == (True,)
        assert conn.execute('SELECT * FROM txt.fuzzy_items(%s, 0.6, 10)', ('ab12cd',)).fetchall()
    with _app(pg, world['b'][0]) as conn:
        assert conn.execute('SELECT * FROM txt.fragment_items(%s, 10)', ('12c',)).fetchall() == []
        assert conn.execute('SELECT * FROM txt.word_items(%s, 10)', (['9xz'],)).fetchall() == []
        assert (
            conn.execute('SELECT * FROM txt.fuzzy_items(%s, 0.6, 10)', ('ab12cd',)).fetchall() == []
        )
        assert conn.execute(
            'SELECT txt.box_text_has(%s, %s)', (world['a'][1], '12c')
        ).fetchone() == (False,)
        assert conn.execute(
            'SELECT txt.line_text_has(%s, %s)', (world['a'][1], ['9xz'])
        ).fetchone() == (False,)


def test_a_writer_takes_only_items_of_the_bound_project(pg, world) -> None:
    with _app(pg, world['b'][0]) as conn:
        written = conn.execute(
            'SELECT txt.put_box_text(%s, %s)', ([world['a'][1]], ['stolen'])
        ).fetchone()
    assert written == (0,)
    with _app(pg, world['a'][0]) as conn:
        assert (
            conn.execute('SELECT * FROM txt.fragment_items(%s, 10)', ('stolen',)).fetchall() == []
        )


@pytest.mark.parametrize('scope', ['deployment', 'core'])
def test_a_scope_that_is_not_a_bound_project_is_refused(pg, world, scope: str) -> None:
    with (
        _app(pg, None, scope) as conn,
        pytest.raises(errors.InsufficientPrivilege, match='project_scope_required'),
    ):
        conn.execute('SELECT * FROM txt.fragment_items(%s, 10)', ('12c',))


def test_a_project_scope_with_no_project_id_raises_not_returns_nothing(pg, world) -> None:
    with (
        _app(pg, None) as conn,
        pytest.raises(errors.InsufficientPrivilege, match='project_not_bound'),
    ):
        conn.execute('SELECT * FROM txt.fragment_items(%s, 10)', ('12c',))
    with (
        _app(pg, None) as conn,
        pytest.raises(errors.InsufficientPrivilege, match='project_not_bound'),
    ):
        conn.execute('SELECT count(*) FROM photos')


def test_a_malformed_argument_is_refused_by_name(pg, world) -> None:
    with (
        _app(pg, world['a'][0]) as conn,
        pytest.raises(errors.InvalidParameterValue, match='text_fragment_invalid'),
    ):
        conn.execute('SELECT * FROM txt.fragment_items(%s, 10)', ('a%c',))


def test_the_application_role_has_no_right_on_the_copies_but_runs_the_functions(pg, world) -> None:
    app = pg.settings.app_user
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for table in txt_search.TABLES:
            assert conn.execute(
                "SELECT has_table_privilege(%s, %s, 'SELECT, INSERT, UPDATE, DELETE')",
                (app, f'txt.{table}'),
            ).fetchone() == (False,)
        for function in roles.TEXT_FUNCTIONS:
            assert conn.execute(
                "SELECT has_function_privilege(%s, %s, 'EXECUTE'), has_function_privilege('public', %s, 'EXECUTE')",
                (app, f'txt.{function}', f'txt.{function}'),
            ).fetchone() == (True, False)


def test_every_function_is_a_definer_owned_by_the_text_role_with_a_fixed_search_path(pg) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT p.proname, p.prosecdef, p.proowner::regrole::text, p.proconfig::text[] '
            "FROM pg_proc p WHERE p.pronamespace = 'txt'::regnamespace"
        ).fetchall()
    assert len(rows) == len(roles.TEXT_FUNCTIONS)
    for name, definer, owner, config in rows:
        # ``deletion_keys`` and ``lookalike_key`` are the pure helpers: they read no table, so they are not definer functions
        assert definer is (name not in ('deletion_keys', 'lookalike_key')), name
        assert owner == roles.TEXT_OWNER, name
        assert any(c.startswith('search_path=pg_catalog, pg_temp') for c in config), name


def test_the_installed_function_text_is_the_files(pg) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        installed: dict[str, str] = dict(
            conn.execute(
                "SELECT proname, prosrc FROM pg_proc WHERE pronamespace = 'txt'::regnamespace"
            ).fetchall()
        )
    for statement in live_statements('functions'):
        match = re.match(
            r'CREATE OR REPLACE FUNCTION txt\.(\w+)\(.*?\$f\$(.*)\$f\$$', statement, re.S
        )
        if match:
            assert installed[match.group(1)] == match.group(2), match.group(1)
