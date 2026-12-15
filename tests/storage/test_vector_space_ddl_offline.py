"""A new project's vector tables: made once at create, one transaction per space, never twice
(15a section 6.1). Offline: the ``op_vector`` engine is a fake that records the statements."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import re
import uuid
from typing import TYPE_CHECKING, Any

import psycopg.errors
import pytest
from sqlalchemy.exc import DBAPIError

from src.db import lock_retry
from src.db.repos.embedding_spaces import SpaceRow
from src.services.embedding_spaces import ddl
from src.services.projects import lifecycle
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@dataclasses.dataclass(frozen=True)
class _Space:
    space_key: str
    dim: int
    target: str = 'item'


def _space(space_key: str, dim: int, target: str = 'item') -> SpaceRow:
    return fake_as(SpaceRow, _Space(space_key, dim, target))


class _Result:
    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar_one(self) -> Any:
        return self._value


class _Engine:
    """The pool double: ``existing`` tables answer ``to_regclass``; ``flags_off`` answer the
    row-security check false; a table's size triggers are counted from the ``CREATE TRIGGER``
    statements run on it, as ``pg_trigger`` would. Every transaction is a list of the statements run in it."""

    def __init__(self) -> None:
        self.existing: set[str] = set()
        self.flags_off: set[str] = set()
        self.size_triggers: dict[str, int] = {}
        self.transactions: list[list[str]] = []
        self.isolation: list[str] = []
        self.lock_waits_left = 0  # CREATE TABLEs that end on lock_timeout before one goes through
        self.disposed = False

    def execution_options(self, **options: Any) -> _Engine:
        self.isolation.append(options['isolation_level'])
        return self

    @contextlib.asynccontextmanager
    async def begin(self) -> AsyncIterator[_Engine]:
        self.transactions.append([])
        yield self

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Result:
        sql = str(statement)
        self.transactions[-1].append(sql)
        if sql.startswith('CREATE TABLE') and self.lock_waits_left:
            self.lock_waits_left -= 1
            orig = psycopg.errors.LockNotAvailable('canceling statement due to lock timeout')
            raise DBAPIError(sql, None, orig)  # a rolled-back transaction leaves no table
        if sql.startswith('SELECT to_regclass'):
            return _Result(params is not None and params['name'] in self.existing)
        if sql.startswith('SELECT relrowsecurity'):
            return _Result(not any(f"'{t}'" in sql for t in self.flags_off))
        if sql.startswith('SELECT count(*) FROM pg_trigger'):
            return _Result(self.size_triggers.get(params['name'] if params else '', 0))
        if sql.startswith('CREATE TABLE'):
            self.existing.add(sql.split()[2])
        if match := re.match(
            r'CREATE OR REPLACE TRIGGER size_counter_\w+ AFTER \w+ ON (\S+) ', sql
        ):
            self.size_triggers[match[1]] = self.size_triggers.get(match[1], 0) + 1
        return _Result(None)

    async def dispose(self) -> None:
        self.disposed = True


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> _Engine:
    fake = _Engine()
    monkeypatch.setattr(ddl, 'new_vector_async_engine', lambda _name: fake)
    monkeypatch.setenv('OP_DB_APP_USER', 'op_app')
    monkeypatch.setattr(
        lock_retry,
        'DDL_POLICY',
        lock_retry.LockRetryPolicy(
            lock_timeout_s=5, budget_s=0.5, backoff_initial_s=0.001, backoff_max_s=0.002
        ),
    )
    return fake


_SPACES = [_space('item_pe', 1024), _space('frame_pe', 1024, 'frame')]


def test_each_missing_table_is_made_whole_in_its_own_transaction_with_its_checks(
    engine: _Engine,
) -> None:
    created = asyncio.run(ddl.create_space_tables(7, _SPACES))
    assert created == ['vec.v7_f_frame_pe', 'vec.v7_i_item_pe']
    assert engine.isolation == ['READ COMMITTED'] * 2
    assert len(engine.transactions) == 2
    for tx, key in zip(engine.transactions, ('f_frame_pe', 'i_item_pe'), strict=True):
        assert tx[0] == "SET LOCAL lock_timeout = '5s'"
        assert tx[1] == 'SELECT pg_backend_pid()'
        assert tx[2].startswith('SELECT to_regclass')
        assert tx[3].startswith(f'CREATE TABLE vec.v7_{key} (')
        assert f'GRANT SELECT, INSERT, DELETE ON vec.v7_{key} TO op_app' in tx
        assert tx[-1].startswith('SELECT relrowsecurity AND relforcerowsecurity')
    assert engine.disposed


def test_a_rerun_makes_nothing_and_checks_the_tables_again(engine: _Engine) -> None:
    asyncio.run(ddl.create_space_tables(7, _SPACES))
    engine.transactions.clear()
    assert asyncio.run(ddl.create_space_tables(7, _SPACES)) == []
    assert [len(tx) for tx in engine.transactions] == [5, 5]
    assert not any(s.startswith('CREATE') for tx in engine.transactions for s in tx)


def test_a_create_that_waits_out_lock_timeout_is_retried_whole_and_made_once(
    engine: _Engine,
) -> None:
    engine.lock_waits_left = 2
    assert asyncio.run(ddl.create_space_tables(7, [_space('item_pe', 1024)])) == [
        'vec.v7_i_item_pe'
    ]
    assert len(engine.transactions) == 3
    for tx in engine.transactions:
        assert tx[0] == "SET LOCAL lock_timeout = '5s'"
        assert tx[2].startswith('SELECT to_regclass')  # each try looks again before it creates
    created = [s for tx in engine.transactions for s in tx if s.startswith('CREATE TABLE')]
    assert len(created) == 3  # two ended on the lock, one went through
    assert sum('GRANT SELECT' in s for tx in engine.transactions for s in tx) == 1
    assert engine.disposed


def test_a_create_that_never_gets_its_lock_fails_naming_the_table_and_closes_the_pool(
    engine: _Engine,
) -> None:
    engine.lock_waits_left = 10_000
    with pytest.raises(lock_retry.LockWaitExhaustedError, match=re.escape('vec.v7_i_item_pe')):
        asyncio.run(ddl.create_space_tables(7, [_space('item_pe', 1024)]))
    assert engine.disposed
    assert 'vec.v7_i_item_pe' not in engine.existing


def test_a_table_made_before_the_size_counters_gets_its_triggers(engine: _Engine) -> None:
    engine.existing.add('vec.v7_i_item_pe')
    assert asyncio.run(ddl.create_space_tables(7, [_space('item_pe', 1024)])) == []
    (tx,) = engine.transactions
    assert tx[0] == "SET LOCAL lock_timeout = '5s'"
    assert sum(s.startswith('CREATE OR REPLACE TRIGGER size_counter_') for s in tx) == 4
    assert engine.size_triggers == {'vec.v7_i_item_pe': 4}


def test_a_table_without_forced_row_security_is_refused_and_the_pool_is_closed(
    engine: _Engine,
) -> None:
    engine.existing.add('vec.v7_i_item_pe')
    engine.flags_off.add('vec.v7_i_item_pe')
    with pytest.raises(ddl.VectorTableError, match=re.escape('vec.v7_i_item_pe')):
        asyncio.run(ddl.create_space_tables(7, [_space('item_pe', 1024)]))
    assert engine.disposed


def test_a_project_create_makes_the_tables_of_the_spaces_its_row_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = uuid.uuid4()
    stored = [_space('item_pe', 1024)]
    seen: dict[str, Any] = {}

    async def run_repo(_reason: str, fn: Any, *args: Any) -> Any:
        seen['read'] = (fn, args)
        return stored

    async def create(lock_key: int, spaces: Any) -> list[str]:
        seen['create'] = (lock_key, spaces)
        return ['vec.v7_i_item_pe']

    monkeypatch.setattr(lifecycle, 'run_repo', run_repo)
    monkeypatch.setattr(lifecycle, 'create_space_tables', create)
    record = _record(id=project_id, lock_key=7)
    assert asyncio.run(lifecycle.create_vector_tables(record)) == ['vec.v7_i_item_pe']
    assert seen['read'] == (lifecycle.list_spaces, (project_id,))
    assert seen['create'] == (7, stored)


def test_a_record_without_a_database_row_is_refused() -> None:
    with pytest.raises(RuntimeError, match="project 'p' has no database row"):
        asyncio.run(lifecycle.create_vector_tables(_record(id=None, lock_key=None)))


@dataclasses.dataclass(frozen=True)
class _Record:
    """The fields of ``ProjectRecord`` the create step reads."""

    slug: str
    id: uuid.UUID | None
    lock_key: int | None


def _record(**fields: Any) -> Any:
    return _Record(slug='p', **fields)


class _StopError(Exception):
    """Ends the create after the step under test."""


def test_a_project_build_makes_its_vector_tables_after_the_registry_sees_the_project(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from families_b.support import record_for

    order: list[str] = []

    class _Registry:
        async def refresh_strict(self) -> None:
            order.append('registry')

        async def ensure_fresh(self) -> None:
            return None

    async def tables(record: Any) -> list[str]:
        order.append(f'vector_tables:{record.lock_key}')
        raise _StopError

    async def run_repo(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(lifecycle, 'get_project_registry', _Registry)
    monkeypatch.setattr(lifecycle, 'create_vector_tables', tables)
    monkeypatch.setattr(lifecycle, 'run_repo', run_repo)
    record = record_for(uuid.uuid4(), 'fresh', lock_key=9)
    record = dataclasses.replace(
        record,
        resources=dataclasses.replace(
            record.resources,
            upload_root=tmp_path / 'uploads',
            project_state_dir=tmp_path / 'state',
        ),
    )
    with pytest.raises(_StopError):
        asyncio.run(lifecycle.build_project(record, activate=False))
    assert order == ['registry', 'vector_tables:9']
