"""DDL that waits on a lock is retried in short transactions and names its blockers when it gives up
(offline: the pool is a recorder, the lock error is the one psycopg raises for SQLSTATE 55P03)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any, cast

import psycopg.errors
import pytest
from sqlalchemy.exc import DBAPIError

from src.db import lock_retry


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncEngine

_BLOCKER_ROW = (4321, 'op_app', 'op-jobs-worker', 'idle in transaction')
FAST = lock_retry.LockRetryPolicy(
    lock_timeout_s=2,
    budget_s=0.3,
    backoff_initial_s=0.001,
    backoff_max_s=0.002,
    probe_interval_s=0.01,
)


def lock_timeout() -> DBAPIError:
    orig = psycopg.errors.LockNotAvailable('canceling statement due to lock timeout')
    return DBAPIError('CREATE TABLE ...', None, orig)


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def scalar_one(self) -> Any:
        return self._rows[0][0]

    def all(self) -> list[tuple[Any, ...]]:
        return self._rows


class _Pool:
    """``begin`` is the DDL connection (pid 77), ``connect`` the probe's; the probe sees one blocker."""

    def __init__(self) -> None:
        self.transactions: list[list[str]] = []
        self.isolation: list[str] = []
        self.probe_pids: list[int] = []

    def execution_options(self, **options: Any) -> _Pool:
        self.isolation.append(options['isolation_level'])
        return self

    @contextlib.asynccontextmanager
    async def begin(self) -> AsyncIterator[_Pool]:
        self.transactions.append([])
        yield self

    @contextlib.asynccontextmanager
    async def connect(self) -> AsyncIterator[_Pool]:
        yield self

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Result:
        sql = str(statement)
        if 'pg_blocking_pids' in sql:
            assert params is not None
            self.probe_pids.append(params['pid'])
            return _Result([_BLOCKER_ROW])
        self.transactions[-1].append(sql)
        if sql == 'SELECT pg_backend_pid()':
            return _Result([(77,)])
        return _Result([])


def _run(pool: _Pool, work: Callable[[Any], Awaitable[Any]], what: str) -> Any:
    engine = cast('AsyncEngine', pool)
    return asyncio.run(lock_retry.run_ddl_with_lock_retry(engine, work, what=what, policy=FAST))


def test_a_lock_timeout_is_retried_in_a_new_transaction_until_the_work_gets_through(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool = _Pool()
    tries = 0

    async def work(_conn: Any) -> str:
        nonlocal tries
        tries += 1
        await asyncio.sleep(0.05)  # long enough for the probe to see the blocker
        if tries <= 2:
            raise lock_timeout()
        return 'done'

    with caplog.at_level(logging.WARNING, logger='src.db.lock_retry'):
        result = _run(pool, work, 'create t')
    assert result == 'done'
    assert tries == 3
    assert pool.isolation == ['READ COMMITTED'] * 3
    for tx in pool.transactions:
        assert tx[:2] == ["SET LOCAL lock_timeout = '2s'", 'SELECT pg_backend_pid()']
    assert set(pool.probe_pids) == {77}
    retries = [r.getMessage() for r in caplog.records if 'ddl_lock_wait_retry' in r.getMessage()]
    assert len(retries) == 2
    assert all('what=create t' in m and 'pid 4321' in m and 'op-jobs-worker' in m for m in retries)


def test_a_wait_that_outlasts_the_budget_fails_naming_the_blockers() -> None:
    pool = _Pool()
    tries = 0

    async def work(_conn: Any) -> None:
        nonlocal tries
        tries += 1
        await asyncio.sleep(0.05)
        raise lock_timeout()

    with pytest.raises(lock_retry.LockWaitExhaustedError) as raised:
        _run(pool, work, 'create t')
    message = str(raised.value)
    assert 'create t' in message
    assert f'after {tries} tries' in message
    assert (
        "pid 4321 (user 'op_app', application_name 'op-jobs-worker', state 'idle in transaction')"
        in message
    )
    assert tries > 1
    assert raised.value.blockers == (lock_retry.Blocker(*_BLOCKER_ROW),)
    assert isinstance(raised.value.__cause__, DBAPIError)
    assert len(pool.transactions) == tries


def test_another_database_error_is_raised_at_once_without_a_retry() -> None:
    pool = _Pool()

    async def work(_conn: Any) -> None:
        raise DBAPIError('CREATE TABLE ...', None, psycopg.errors.UndefinedTable('no table'))

    with pytest.raises(DBAPIError):
        _run(pool, work, 'x')
    assert len(pool.transactions) == 1


def test_a_blocker_that_the_role_cannot_see_is_named_by_its_pid_alone() -> None:
    assert str(lock_retry.Blocker(9, None, None, None)) == 'pid 9 (details not visible)'
