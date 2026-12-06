"""The superuser bootstrap and the owner's grants, run against a recording connection.

15a section 6.1 and 02a section 1.5: the roles and everything the schema owner may not create
(``CREATE`` on the database is the owner's missing right) are made by the bootstrap, as the
superuser; the owner role only grants and creates inside what it owns. No server is involved: what a
server must answer (that PostgreSQL accepts each statement) is in the ``db`` tests of this change.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import pytest

from src.config.database import DatabaseSettings
from src.db import roles


if TYPE_CHECKING:
    from pathlib import Path

    from psycopg import Connection


# Every extension the bootstrap installs; a fake server that offers fewer is refused.
_SERVER_EXTENSIONS = (
    'pg_trgm', 'btree_gin', 'fuzzystrmatch', 'vchord', 'pg_stat_statements', 'unaccent',
)  # fmt: skip


class RecordingConnection:
    """Stands for a psycopg connection: keeps every statement, answers the two catalog lookups."""

    def __init__(
        self,
        *,
        existing_roles: set[str] | None = None,
        available: set[str] | None = None,
        text_functions: bool = False,
        superuser: bool = True,
        preloaded: str = 'vchord,pg_stat_statements,auto_explain',
    ):
        self.statements: list[str] = []
        self._preloaded = preloaded
        self._text_functions = text_functions
        self._superuser = superuser
        self._roles = set(existing_roles or ())
        self._available = set(available or ())

    @property
    def connection(self) -> Connection:
        return cast('Connection', self)

    def execute(self, query, params=None):
        text = query if isinstance(query, str) else query.as_string()
        self.statements.append(text)
        row: tuple[object, ...] | None = None
        if 'shared_preload_libraries' in text:
            row = (self._preloaded,)
        elif 'rolsuper' in text:
            row = (self._superuser,)
        elif 'FROM pg_roles' in text:
            row = (1,) if params and params[0] in self._roles else None
        elif 'FROM pg_proc' in text:
            row = (1,) if self._text_functions else None
        elif 'FROM pg_available_extensions' in text:
            row = (1,) if params and params[0] in self._available else None
        return _Result(row)


class _Result:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


@pytest.fixture
def settings(tmp_path: Path) -> DatabaseSettings:
    files = {}
    for name in ('app', 'owner', 'super', 'vector'):
        path = tmp_path / f'{name}_password'
        path.write_text(f'pw-{name}')
        files[name] = path
    return DatabaseSettings(
        host='postgres',
        direct_host='postgres',
        port=5432,
        name='openprocessor',
        app_user='op_app',
        owner_user='op_owner',
        app_password_file=files['app'],
        owner_password_file=files['owner'],
        super_password_file=files['super'],
        vector_password_file=files['vector'],
        sslmode='prefer',
        pooler='none',
        api_replicas=1,
        api_connections_total=128,
    )


def _joined(conn: RecordingConnection) -> str:
    return '\n'.join(conn.statements)


def test_the_bootstrap_creates_the_vector_role_without_super_or_bypass_rights(settings) -> None:
    conn = RecordingConnection()
    roles.ensure_roles(conn.connection, settings)
    create = next(s for s in conn.statements if 'ROLE "op_vector"' in s and s.startswith('CREATE'))
    assert 'LOGIN' in create
    assert 'NOSUPERUSER' in create
    assert 'NOBYPASSRLS' in create
    assert "PASSWORD 'pw-vector'" in create
    # its own timeouts are on the role: SET ROLE would not apply them (15a section 6.1)
    assert 'ALTER ROLE "op_vector" SET "statement_timeout" = \'0\'' in _joined(conn)
    assert 'ALTER ROLE "op_vector" SET "lock_timeout" = \'0\'' in _joined(conn)


def test_the_application_role_gets_a_valid_default_vchordrq_probe_count(settings) -> None:
    conn = RecordingConnection()
    roles.ensure_roles(conn.connection, settings)
    assert 'ALTER ROLE "op_app" SET "vchordrq.probes" = \'1\'' in _joined(conn)


def test_a_rerun_alters_an_existing_vector_role(settings) -> None:
    conn = RecordingConnection(existing_roles={'op_vector'})
    roles.ensure_roles(conn.connection, settings)
    assert any(s.startswith('ALTER ROLE "op_vector" WITH LOGIN') for s in conn.statements)
    assert not any(s.startswith('CREATE ROLE "op_vector"') for s in conn.statements)


def test_the_vector_role_is_never_granted_to_another_role(settings) -> None:
    conn = RecordingConnection(available=set(_SERVER_EXTENSIONS))
    roles.ensure_roles(conn.connection, settings)
    roles.prepare_database(conn.connection, settings)
    roles.apply_grants(conn.connection, settings)
    for statement in conn.statements:
        assert not statement.startswith('GRANT "op_vector" TO'), statement
        assert not statement.startswith('GRANT op_vector TO'), statement


def test_the_database_step_makes_what_the_owner_may_not_create(settings) -> None:
    conn = RecordingConnection(available=set(_SERVER_EXTENSIONS))
    roles.prepare_database(conn.connection, settings)
    sql = _joined(conn)
    # CREATE SCHEMA needs CREATE on the database, and CREATE EXTENSION does too even for a trusted one
    assert 'CREATE SCHEMA IF NOT EXISTS "vec" AUTHORIZATION "op_owner"' in sql
    assert 'CREATE EXTENSION IF NOT EXISTS "pg_trgm"' in sql
    # VectorChord brings pgvector's vector type with it (vchord.control: requires = 'vector')
    assert 'CREATE EXTENSION IF NOT EXISTS "vchord" WITH SCHEMA "public" CASCADE' in sql
    assert 'CREATE EXTENSION IF NOT EXISTS "btree_gin"' in sql
    assert 'CREATE SCHEMA IF NOT EXISTS "txt" AUTHORIZATION "op_text_owner"' in sql
    assert 'GRANT CONNECT ON DATABASE "openprocessor" TO "op_vector"' in sql


@pytest.mark.parametrize('missing', _SERVER_EXTENSIONS)
def test_a_server_without_either_extension_is_refused_naming_it(settings, missing: str) -> None:
    conn = RecordingConnection(available=set(_SERVER_EXTENSIONS) - {missing})
    with pytest.raises(roles.BootstrapError, match=missing):
        roles.prepare_database(conn.connection, settings)
    assert 'CREATE SCHEMA IF NOT EXISTS "vec" AUTHORIZATION "op_owner"' not in _joined(conn)


@pytest.mark.parametrize('preloaded', ['', 'pg_stat_statements,auto_explain', 'vchordx'])
def test_a_server_that_did_not_preload_vchord_is_refused_naming_the_setting(
    settings, preloaded: str
) -> None:
    """CREATE EXTENSION vchord stops on a server that did not load the library at start; the
    bootstrap says which setting to fix instead."""
    conn = RecordingConnection(available=set(_SERVER_EXTENSIONS), preloaded=preloaded)
    with pytest.raises(roles.BootstrapError, match='shared_preload_libraries'):
        roles.prepare_database(conn.connection, settings)
    assert not any('"vchord"' in s for s in conn.statements if s.startswith('CREATE EXTENSION'))


@pytest.mark.parametrize('preloaded', ['vchord', ' pg_stat_statements , vchord.so ', '"vchord"'])
def test_any_spelling_of_a_vchord_preload_is_accepted(settings, preloaded: str) -> None:
    conn = RecordingConnection(available=set(_SERVER_EXTENSIONS), preloaded=preloaded)
    roles.prepare_database(conn.connection, settings)
    assert 'CREATE EXTENSION IF NOT EXISTS "vchord" WITH SCHEMA "public" CASCADE' in _joined(conn)


def test_the_owner_grants_the_vector_role_its_schema_and_the_project_reference(settings) -> None:
    conn = RecordingConnection()
    roles.apply_grants(conn.connection, settings)
    sql = _joined(conn)
    assert 'GRANT USAGE, CREATE ON SCHEMA vec TO op_vector' in sql
    assert 'GRANT REFERENCES (id) ON projects TO op_vector' in sql
    # the application role may use the schema and nothing more: it never creates a vector table
    assert 'GRANT USAGE ON SCHEMA vec TO "op_app"' in sql
    assert not any('CREATE' in s and 'vec' in s and 'op_app' in s for s in conn.statements)


def test_the_text_search_role_cannot_log_in_or_bypass_and_the_owner_may_only_set_it(
    settings,
) -> None:
    conn = RecordingConnection()
    roles.ensure_roles(conn.connection, settings)
    create = next(s for s in conn.statements if s.startswith('CREATE ROLE "op_text_owner"'))
    for attribute in ('NOLOGIN', 'NOSUPERUSER', 'NOCREATEDB', 'NOCREATEROLE', 'NOBYPASSRLS'):
        assert attribute in create
    assert 'PASSWORD' not in create
    assert (
        'GRANT "op_text_owner" TO "op_owner" WITH ADMIN FALSE, INHERIT FALSE, SET TRUE'
        in conn.statements
    )
    # a superuser bootstrap needs no membership of its own; a managed master user does
    assert not any('TO CURRENT_USER' in s for s in conn.statements)
    managed = RecordingConnection(superuser=False)
    roles.ensure_roles(managed.connection, settings)
    assert 'GRANT "op_text_owner" TO CURRENT_USER WITH SET TRUE' in managed.statements


def test_the_application_gets_the_text_functions_and_nothing_on_the_copies(settings) -> None:
    conn = RecordingConnection(text_functions=True)
    roles.apply_grants(conn.connection, settings)
    start = conn.statements.index('SET ROLE "op_text_owner"')
    end = conn.statements.index('RESET ROLE')
    granted = conn.statements[start + 1 : end]
    assert granted[0] == 'GRANT USAGE ON SCHEMA "txt" TO "op_app"'
    assert len(granted) == 1 + len(roles.TEXT_FUNCTIONS) == 11
    for function, statement in zip(roles.TEXT_FUNCTIONS, granted[1:], strict=True):
        assert statement == f'GRANT EXECUTE ON FUNCTION "txt".{function} TO "op_app"'
    assert not any('ON TABLE' in s and 'txt' in s for s in conn.statements)


def test_no_text_grant_is_made_before_the_functions_exist(settings) -> None:
    conn = RecordingConnection(text_functions=False)
    roles.apply_grants(conn.connection, settings)
    assert not any('op_text_owner' in s for s in conn.statements)


def test_the_text_function_list_is_the_one_the_sql_file_creates() -> None:
    from src.db.migrations.schema_0011 import txt_search

    sql = '\n'.join(txt_search.statements('functions'))
    created = re.findall(r'CREATE OR REPLACE FUNCTION txt\.(\w+)\(([^)]*)\)', sql)
    assert sorted(name for name, _ in created) == sorted(
        f.split('(')[0] for f in roles.TEXT_FUNCTIONS
    )
