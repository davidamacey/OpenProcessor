"""The ``pg`` fixture yields the gate's seeded database when ``OP_CH2_SEED_DATABASE`` is set.

Both paths are driven through the fixture function itself with stand-ins for the server calls:
the seeded path must neither copy a template nor drop anything; the default path still does both.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fixtures import db_xdist_grouping, postgres, seed_cache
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


CACHE_SERVER = PgServer('127.0.0.1', 6001, 'op_super', 'pw')


class _Cache:
    """Stands in for ``SeedCache``: records what a module asked for and answers with a handle."""

    def __init__(self) -> None:
        self.asked: list[tuple[Any, str]] = []

    def copy_into(self, seed: Any, name: str) -> seed_cache.Copied:
        self.asked.append((seed, name))
        return seed_cache.Copied({'project': 'p-1'}, seed_cache.CopyTiming())


def _request(
    secrets: Path, template: str = 'op_template_x', module: Any = None, cache: _Cache | None = None
) -> Any:
    class _Request:
        def __init__(self) -> None:
            self.module = module or SimpleNamespace(__name__='test_x')
            self.asked: list[str] = []

        def getfixturevalue(self, name: str) -> Any:
            self.asked.append(name)
            if name == '_pg_template':
                return SERVER, template, secrets
            assert name == '_seed_host', name
            assert cache is not None, 'the seed cache was asked for and should not have been'
            return postgres._SeedHost(cache, CACHE_SERVER)

    return _Request()


def _seed() -> seed_cache.Seed:
    return seed_cache.Seed(lambda _conn: {'project': 'p-1'})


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
    for role in ('APP', 'OWNER', 'SUPER', 'VECTOR'):
        path = tmp_path / role
        path.write_text(f'stack-{role.lower()}-password\n')
        monkeypatch.setenv(f'OP_DB_{role}_PASSWORD_FILE', str(path))

    database = _first(postgres.pg.__wrapped__(_request(tmp_path), SERVER))

    assert database.settings.name == 'openprocessor'
    # the stack's own passwords (the gate's environment), not the throwaway test ones
    assert database.url('app').password == 'stack-app-password'
    assert database.url('super').password == SERVER.super_password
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
        next(postgres.pg.__wrapped__(_request(tmp_path), SERVER))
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
        next(postgres.pg.__wrapped__(_request(tmp_path), SERVER))


def test_without_the_variable_a_copy_of_the_template_is_made_and_dropped(
    monkeypatch: pytest.MonkeyPatch,
    statements: _Statements,
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)

    database = _first(postgres.pg.__wrapped__(_request(tmp_path), SERVER))

    created, dropped = statements.run
    assert 'CREATE DATABASE' in created
    assert 'TEMPLATE "op_template_x"' in created
    assert 'DROP DATABASE IF EXISTS' in dropped
    assert database.settings.name in created
    assert database.settings.name in dropped


class _Item:
    def __init__(self, *fixtures: str) -> None:
        self.fixturenames = fixtures


class _Hook:
    def __init__(self) -> None:
        self.deselected: list[Any] = []

    def pytest_deselected(self, items: list[Any]) -> None:
        self.deselected += items


def test_a_seeded_run_keeps_only_the_tests_that_read_the_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, behaviour, equality = _Item('pg', 'planner'), _Item('pg_env'), _Item('plan_world', 'pg')
    wiping = _Item('planner', 'pg_registry')  # empties the project registry before each test
    items = [plan, behaviour, equality, wiping]
    hook = _Hook()
    config = SimpleNamespace(hook=hook, getoption=lambda _name: False)

    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)
    postgres.pytest_collection_modifyitems(config, items)
    assert items == [plan, behaviour, equality, wiping]  # no seeded database: every test runs

    monkeypatch.setenv(SEED_DATABASE_ENV, 'openprocessor')
    postgres.pytest_collection_modifyitems(config, items)
    assert items == [plan, equality]
    assert hook.deselected == [behaviour, wiping]


# --- the seed cache -------------------------------------------------------------------------------------


def test_a_module_that_declares_a_seed_gets_a_copy_of_it_on_the_cache_server(
    monkeypatch: pytest.MonkeyPatch, statements: _Statements, tmp_path: Path
) -> None:
    for name in (SEED_DATABASE_ENV, postgres.GATE_PROJECT_ENV, 'PYTEST_XDIST_WORKER'):
        monkeypatch.delenv(name, raising=False)
    cache = _Cache()
    seed = _seed()
    module = SimpleNamespace(__name__='test_x', PG_SEED=seed)
    dropped_on: list[PgServer] = []
    monkeypatch.setattr(postgres, '_run_as_super', lambda server, _s: dropped_on.append(server))

    database = _first(
        postgres.pg.__wrapped__(_request(tmp_path, module=module, cache=cache), SERVER)
    )

    [(asked_seed, name)] = cache.asked
    assert asked_seed is seed
    assert name.startswith('op_seed_copy_')
    assert database.settings.name == name
    assert dict(database.seed) == {'project': 'p-1'}
    assert (database.server.host, database.server.port) == ('127.0.0.1', 6001)
    assert dropped_on == [CACHE_SERVER]  # the copy is dropped where it was made
    with pytest.raises(TypeError):
        database.seed['project'] = 'other'


def test_a_module_without_a_seed_gets_a_copy_of_the_template_and_an_empty_handle(
    monkeypatch: pytest.MonkeyPatch, statements: _Statements, tmp_path: Path
) -> None:
    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)
    request = _request(tmp_path)

    database = _first(postgres.pg.__wrapped__(request, SERVER))

    assert request.asked == ['_pg_template']  # the seed cache was never touched
    assert not database.seed
    assert 'TEMPLATE "op_template_x"' in statements.run[0]
    assert database.server is SERVER


@pytest.mark.parametrize('variable', [SEED_DATABASE_ENV, postgres.GATE_PROJECT_ENV])
def test_with_a_gate_variable_set_a_declared_seed_is_ignored(
    monkeypatch: pytest.MonkeyPatch, statements: _Statements, tmp_path: Path, variable: str
) -> None:
    """The gate reads its own database and project; the cache is not used at all (plan 4)."""
    monkeypatch.setenv(variable, 'openprocessor')
    monkeypatch.delenv(
        SEED_DATABASE_ENV if variable != SEED_DATABASE_ENV else postgres.GATE_PROJECT_ENV,
        raising=False,
    )
    module = SimpleNamespace(__name__='test_x', PG_SEED=_seed(), PG_MODULE_OWN_SEED=_seed())
    if variable == SEED_DATABASE_ENV:
        monkeypatch.setenv(URL_ENV, 'postgresql://op_super:pw@127.0.0.1:5999/postgres')
        monkeypatch.setattr(postgres, '_database_exists', lambda _server, _name: True)
        monkeypatch.setattr(postgres, '_seeded_database', lambda _server, name: _seeded(name))
    request = _request(tmp_path, module=module)

    database = _first(postgres.pg.__wrapped__(request, SERVER))
    own = _first(postgres.pg_module_own.__wrapped__(request))

    assert '_seed_host' not in request.asked
    assert not database.seed
    assert not own.seed


def _seeded(name: str) -> postgres.PgDatabase:
    return postgres.PgDatabase(
        SERVER, postgres.replace(postgres.DatabaseSettings.from_env(), name=name)
    )


def test_each_fixture_reads_its_own_declaration(
    monkeypatch: pytest.MonkeyPatch, statements: _Statements, tmp_path: Path
) -> None:
    for name in (SEED_DATABASE_ENV, postgres.GATE_PROJECT_ENV):
        monkeypatch.delenv(name, raising=False)
    only_pg = SimpleNamespace(__name__='test_x', PG_SEED=_seed())
    only_own = SimpleNamespace(__name__='test_x', PG_MODULE_OWN_SEED=_seed())
    cache = _Cache()

    assert not _first(postgres.pg_module_own.__wrapped__(_request(tmp_path, module=only_pg))).seed
    assert not _first(postgres.pg.__wrapped__(_request(tmp_path, module=only_own), SERVER)).seed
    assert cache.asked == []
    own = _first(
        postgres.pg_module_own.__wrapped__(_request(tmp_path, module=only_own, cache=cache))
    )
    assert dict(own.seed) == {'project': 'p-1'}


def test_a_module_attribute_that_is_not_a_seed_is_refused(
    monkeypatch: pytest.MonkeyPatch, statements: _Statements, tmp_path: Path
) -> None:
    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)
    monkeypatch.delenv(postgres.GATE_PROJECT_ENV, raising=False)
    module = SimpleNamespace(__name__='test_x', PG_SEED=lambda _conn: {})
    with pytest.raises(TypeError, match='must be a Seed'):
        next(postgres.pg.__wrapped__(_request(tmp_path, module=module), SERVER))


def test_a_database_adds_a_line_to_the_size_log_before_it_is_dropped(
    monkeypatch: pytest.MonkeyPatch, statements: _Statements, tmp_path: Path
) -> None:
    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)
    log = tmp_path / 'sizes.jsonl'
    monkeypatch.setenv(db_xdist_grouping.SIZE_LOG_ENV, str(log))
    monkeypatch.setattr(postgres, '_database_size', lambda _server, _name: 4242)
    module = SimpleNamespace(__name__='test_sizes')

    database = _first(postgres.pg.__wrapped__(_request(tmp_path, module=module), SERVER))

    [line] = log.read_text().splitlines()
    assert json.loads(line) == {
        'module': 'test_sizes',
        'database': database.settings.name,
        'bytes': 4242,
    }
    assert 'DROP DATABASE' in statements.run[-1]


def test_without_the_size_log_variable_no_size_is_read(
    monkeypatch: pytest.MonkeyPatch, statements: _Statements, tmp_path: Path
) -> None:
    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)
    monkeypatch.delenv(db_xdist_grouping.SIZE_LOG_ENV, raising=False)

    def refuse(_server: PgServer, _name: str) -> int:
        msg = 'no size log is set'
        raise AssertionError(msg)

    monkeypatch.setattr(postgres, '_database_size', refuse)
    _first(postgres.pg.__wrapped__(_request(tmp_path), SERVER))


# --- --seed-warm ----------------------------------------------------------------------------------------


class _Func:
    def __init__(self, module: Any, *fixtures: str) -> None:
        self.module = module
        self.fixturenames = fixtures


def test_seed_warm_keeps_one_test_for_each_seed_and_drops_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeded = SimpleNamespace(PG_SEED=_seed())
    both = SimpleNamespace(PG_SEED=_seed(), PG_MODULE_OWN_SEED=_seed())
    plain = SimpleNamespace()
    first, second = _Func(seeded, 'world', 'pg'), _Func(seeded, 'pg')
    unseeded = _Func(plain, 'pg')
    needs_both = [
        _Func(both, 'pg'),
        _Func(both, 'pg_module_own'),
        _Func(both, 'pg', 'pg_module_own'),
    ]
    hook = _Hook()
    items = [first, second, unseeded, *needs_both]
    config = SimpleNamespace(hook=hook, getoption=lambda name: name == 'seed_warm')

    postgres.pytest_collection_modifyitems(config, items)

    assert items == [first, needs_both[0], needs_both[1]]
    assert hook.deselected == [second, unseeded, needs_both[2]]


def test_seed_warm_sets_up_the_fixtures_and_runs_no_test_body() -> None:
    warm = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: name == 'seed_warm'))
    normal = SimpleNamespace(config=SimpleNamespace(getoption=lambda _name: False))
    assert postgres.pytest_pyfunc_call(warm) is True
    assert postgres.pytest_pyfunc_call(normal) is None


def test_the_report_header_names_the_cache_of_a_db_run_and_nothing_for_other_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(seed_cache.SERVER_URL_ENV, raising=False)
    monkeypatch.delenv(SEED_DATABASE_ENV, raising=False)
    monkeypatch.delenv(postgres.GATE_PROJECT_ENV, raising=False)
    db = SimpleNamespace(option=SimpleNamespace(markexpr='db and not events_server'))
    other = SimpleNamespace(option=SimpleNamespace(markexpr='not db'))

    assert postgres.pytest_report_header(other) is None
    assert postgres.pytest_report_header(db) == (
        f'db seed cache: per run ({seed_cache.SERVER_URL_ENV} unset)'
    )
    monkeypatch.setenv(postgres.GATE_PROJECT_ENV, 'p')
    assert 'off' in str(postgres.pytest_report_header(db))
