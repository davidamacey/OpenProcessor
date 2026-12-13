"""The connection layer builds every unpooled connection: conninfo, URL, pool class, timeouts, names.

``src/db/engine.py`` is the one place that opens a connection (plan 18 section 3.1, ``check_sql_layer.py``
rule 4). These tests read the built conninfo string and engine; they open no connection and need no server.
Docs: psycopg 3 ``make_conninfo`` (https://www.psycopg.org/psycopg3/docs/api/connections.html) and libpq
parameters (https://www.postgresql.org/docs/current/libpq-connect.html#LIBPQ-PARAMKEYWORDS); SQLAlchemy 2.x
``create_engine`` and ``NullPool`` (https://docs.sqlalchemy.org/en/21/core/engines.html,
https://docs.sqlalchemy.org/en/21/core/pooling.html#sqlalchemy.pool.NullPool).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import pytest
from psycopg.conninfo import conninfo_to_dict
from sqlalchemy import pool

from src.config.database import CONNECT_TIMEOUT_S, MAINTENANCE_DATABASE, DatabaseSettings
from src.db import engine as db_engine
from src.tasks import beat_lock


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> DatabaseSettings:
    for role in ('app', 'owner', 'super', 'vector'):
        password = tmp_path / f'{role}_password'
        password.write_text(f'{role}-secret p@ss\n')
        monkeypatch.setenv(f'OP_DB_{role.upper()}_PASSWORD_FILE', str(password))
    monkeypatch.setenv('OP_DB_HOST', 'pooler.internal')
    monkeypatch.setenv('OP_DB_DIRECT_HOST', 'db.internal')
    monkeypatch.setenv('OP_DB_PORT', '6543')
    monkeypatch.setenv('OP_DB_NAME', 'live_lib')
    monkeypatch.setenv('OP_DB_SSLMODE', 'require')
    return DatabaseSettings.from_env()


def test_conninfo_goes_to_the_direct_host_as_the_role_with_the_name_and_timeout(settings) -> None:
    info = conninfo_to_dict(db_engine.direct_conninfo(settings, 'app', 'other_db', 'op-test-1'))
    assert info['host'] == 'db.internal'
    assert info['port'] == '6543'
    assert info['dbname'] == 'other_db'
    assert info['user'] == 'op_app'
    assert info['password'] == 'app-secret p@ss'
    assert info['sslmode'] == 'require'
    assert info['application_name'] == 'op-test-1'
    assert info['connect_timeout'] == str(CONNECT_TIMEOUT_S)


def test_conninfo_has_no_keepalives_unless_asked(settings) -> None:
    info = conninfo_to_dict(db_engine.direct_conninfo(settings, 'super', 'postgres', 'op-test'))
    assert not {k for k in info if k.startswith('keepalives') or k == 'tcp_user_timeout'}
    assert info['user'] == 'op_super'


def test_conninfo_keepalives_probe_idle_connection_and_bound_a_stuck_send(settings) -> None:
    info = conninfo_to_dict(
        db_engine.direct_conninfo(settings, 'app', 'postgres', 'op-test', keepalives=True)
    )
    assert info['keepalives'] == '1'
    assert info['keepalives_idle'] == '10'
    assert info['keepalives_interval'] == '5'
    assert info['keepalives_count'] == '3'
    assert info['tcp_user_timeout'] == '30000'


def test_conninfo_timeout_follows_the_one_constant(
    settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(db_engine, 'CONNECT_TIMEOUT_S', 2)
    info = conninfo_to_dict(db_engine.direct_conninfo(settings, 'app', 'postgres', 'op-test'))
    assert info['connect_timeout'] == '2'


def test_the_beat_lock_conninfo_is_the_maintenance_database_with_keepalives(settings) -> None:
    info = conninfo_to_dict(beat_lock.conninfo(settings))
    assert info['dbname'] == MAINTENANCE_DATABASE
    assert info['host'] == 'db.internal'
    assert info['user'] == 'op_app'
    assert info['application_name'] == f'op-beat-{os.getpid()}'
    assert info['keepalives'] == '1'
    assert info['tcp_user_timeout'] == '30000'


@pytest.mark.parametrize('autocommit', [False, True])
def test_server_engine_is_the_unpooled_direct_superuser_on_the_named_database(
    settings, autocommit: bool
) -> None:
    engine = db_engine.server_engine(
        settings, 'scratch_db', 'op-backup-test', autocommit=autocommit
    )
    try:
        assert engine.url.username == 'op_super'
        assert engine.url.password == 'super-secret p@ss'
        assert engine.url.host == 'db.internal'
        assert engine.url.port == 6543
        assert engine.url.database == 'scratch_db'
        assert engine.url.query == {'sslmode': 'require', 'application_name': 'op-backup-test'}
        assert isinstance(engine.pool, pool.NullPool)
        assert engine.hide_parameters is True
        assert engine.dialect._on_connect_isolation_level == ('AUTOCOMMIT' if autocommit else None)
    finally:
        engine.dispose()


def test_the_unpooled_engine_bounds_the_connect_and_replaces_only_the_database(settings) -> None:
    engine = db_engine._unpooled_engine(
        settings, 'vector', 'op-migrate-x', direct=True, isolation_level='AUTOCOMMIT'
    )
    try:
        assert engine.url.username == 'op_vector'
        assert engine.url.database == 'live_lib'
        assert engine.url.query['application_name'] == 'op-migrate-x'
    finally:
        engine.dispose()
    through_pooler = db_engine._unpooled_engine(settings, 'app', 'op-startup', direct=False)
    try:
        assert through_pooler.url.host == 'pooler.internal'
    finally:
        through_pooler.dispose()


def test_one_off_connection_uses_the_settings_it_is_given_and_disposes_the_engine(
    settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[tuple[Any, ...]] = []
    sentinel = object()
    disposed: list[bool] = []

    class FakeEngine:
        @contextmanager
        def connect(self):
            yield sentinel

        def dispose(self) -> None:
            disposed.append(True)

    def fake(*args: Any, **kwargs: Any) -> FakeEngine:
        built.append((args, kwargs))
        return FakeEngine()

    monkeypatch.setattr(db_engine, '_unpooled_engine', fake)
    with db_engine.one_off_connection(
        'vector', 'op-migrate-0054', settings=settings, isolation_level='AUTOCOMMIT'
    ) as conn:
        assert conn is sentinel
    ((args, kwargs),) = built
    assert args == (settings, 'vector', 'op-migrate-0054')
    assert kwargs == {'direct': True, 'database': None, 'isolation_level': 'AUTOCOMMIT'}
    assert disposed == [True]
