"""The transaction of a graph build and the bound on its statements, without a database: every chunk of a stage
opens its project transaction through ``graph_tx``, which bounds the statements before the body runs
(``SET LOCAL statement_timeout``, https://www.postgresql.org/docs/18/sql-set.html)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos import statement_budget
from src.services.library.graph import scope
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=21)


class _Session:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    async def __aenter__(self) -> _Session:
        self.log.append('session')
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.log.append('session closed')


class _Tx:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    async def __aenter__(self) -> None:
        self.log.append('project_tx')

    async def __aexit__(self, *_exc: object) -> None:
        self.log.append('project_tx ended')


@pytest.mark.asyncio
async def test_the_statements_are_bounded_inside_the_project_transaction_before_the_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []

    async def bound(session: Any, seconds: int) -> None:
        assert isinstance(session, _Session)
        log.append(f'bound {seconds}')

    monkeypatch.setattr(scope, 'async_session_factory', lambda: lambda: _Session(log))

    def project_tx(_session: Any, project: uuid.UUID) -> _Tx:
        log.append(str(project))
        return _Tx(log)

    monkeypatch.setattr(scope, 'project_tx', project_tx)
    monkeypatch.setattr(scope, 'bound_statements', bound)
    async with scope.graph_tx(PROJECT) as session:
        assert isinstance(session, _Session)
        log.append('body')
    assert log == [
        'session',
        str(PROJECT),
        'project_tx',
        f'bound {scope.STATEMENT_TIMEOUT_S}',
        'body',
        'project_tx ended',
        'session closed',
    ]


def test_the_bound_is_minutes_not_the_half_hour_of_a_job_connection() -> None:
    assert 60 <= scope.STATEMENT_TIMEOUT_S <= 600


class _Execute:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> None:
        self.calls.append((str(statement), params))


@pytest.mark.asyncio
async def test_the_bound_is_set_for_the_transaction_only_as_a_bound_parameter() -> None:
    session = _Execute()
    await statement_budget.bound_statements(fake_session(session), 90)
    ((sql, params),) = session.calls
    assert 'set_config' in sql
    assert "'statement_timeout'" in sql
    assert sql.rstrip().endswith(', true)')  # is_local: it ends with the transaction
    assert params == {'limit': '90s'}


@pytest.mark.asyncio
@pytest.mark.parametrize('seconds', [0, -5])
async def test_a_bound_that_would_switch_the_limit_off_is_refused(seconds: int) -> None:
    with pytest.raises(ValueError, match='at least 1'):
        await statement_budget.bound_statements(fake_session(_Execute()), seconds)
