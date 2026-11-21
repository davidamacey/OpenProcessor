"""The ``pg`` fixture yields the gate's seeded database when ``OP_CH2_SEED_DATABASE`` is set.

Both paths are driven through the fixture function itself with stand-ins for the server calls:
the seeded path must neither copy a template nor drop anything; the default path still does both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fixtures import postgres
from fixtures.postgres import SEED_DATABASE_ENV, URL_ENV, DatabaseUnavailable, PgServer


if TYPE_CHECKING:
    from pathlib import Path

SERVER = PgServer('127.0.0.1', 5999, 'op_super', 'pw')


class _Statements:
    def __init__(self) -> None:
        self.run: list[str] = []

    def __call__(self, _server: PgServer, statement: Any) -> None:
        self.run.append(statement.as_string())


@pytest.fixture
def statements(monkeypatch: pytest.MonkeyPatch) -> _Statements:
    recorded = _Statements()
    monkeypatch.setattr(postgres, '_run_as_super', recorded)
    monkeypatch.setattr(
        postgres,
        '_read_protected',
        lambda _conninfo: postgres._Protected(postgres.re.compile('x'), frozenset()),
    )
    return recorded


def _request(secrets: Path, template: str = 'op_template_x') -> Any:
    class _Request:
        def getfixturevalue(self, name: str) -> Any:
            assert name == '_pg_template'
            return SERVER, template, secrets

    return _Request()


def _first(generator: Any) -> Any:
    """What the fixture yields; closing the generator runs its teardown."""
    database = next(generator)
    generator.close()
    return database


def test_a_seeded_database_is_yielded_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
    statements: _Statements,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(SEED_DATABASE_ENV, 'openprocessor')
    monkeypatch.setenv(URL_ENV, 'postgresql://op_super:pw@127.0.0.1:5999/postgres')
    monkeypatch.setattr(postgres, '_database_exists', lambda _server, name: name == 'openprocessor')

    database = _first(postgres.pg.__wrapped__(_request(tmp_path), SERVER, tmp_path_factory))

    assert database.settings.name == 'openprocessor'
    assert database.url('super').database == 'openprocessor'
    assert statements.run == []  # no CREATE DATABASE, no DROP DATABASE
    assert 'openprocessor' not in postgres._PROTECTED  # removed again at the end


def test_a_seeded_database_that_does_not_exist_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    statements: _Statements,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(SEED_DATABASE_ENV, 'missing')
    monkeypatch.setenv(URL_ENV, 'postgresql://op_super:pw@127.0.0.1:5999/postgres')
    monkeypatch.setattr(postgres, '_database_exists', lambda _server, _name: False)

    with pytest.raises(DatabaseUnavailable, match='names no database'):
        next(postgres.pg.__wrapped__(_request(tmp_path), SERVER, tmp_path_factory))
    assert statements.run == []


def test_a_seeded_database_needs_the_server_url(
    monkeypatch: pytest.MonkeyPatch,
    statements: _Statements,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(SEED_DATABASE_ENV, 'openprocessor')
    monkeypatch.delenv(URL_ENV, raising=False)

    with pytest.raises(DatabaseUnavailable, match=URL_ENV):
        next(postgres.pg.__wrapped__(_request(tmp_path), SERVER, tmp_path_factory))


def test_without_the_variable_a_copy_of_the_template_is_made_and_dropped(
    monkeypatch: pytest.MonkeyPatch,
    statements: _Statements,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)

    database = _first(postgres.pg.__wrapped__(_request(tmp_path), SERVER, tmp_path_factory))

    created, dropped = statements.run
    assert 'CREATE DATABASE' in created
    assert 'TEMPLATE "op_template_x"' in created
    assert 'DROP DATABASE IF EXISTS' in dropped
    assert database.settings.name in created
    assert database.settings.name in dropped
