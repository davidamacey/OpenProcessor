"""``start_job_or_busy``: the one place a beat tick starts a job (near-duplicate ticks and the summary
compactor tick both call it)."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients import task_queue
from src.core.exceptions import RequestRejectedError
from src.services.jobs import service as jobs_service
from src.services.periodic import runner


PROJECT = uuid.uuid4()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield 'session'

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    monkeypatch.setattr(runner, 'async_session_factory', lambda: session)
    monkeypatch.setattr(runner, 'project_tx', tx, raising=False)
    monkeypatch.setattr(runner, 'start_job', _recorder(seen))
    return seen


def _recorder(seen: list[dict[str, Any]], error: Exception | None = None) -> Any:
    async def start_job(_session: Any, kind: str, project: Any, **kwargs: Any) -> None:
        seen.append({'kind': kind, 'project': project, **kwargs})
        if error is not None:
            raise error

    return start_job


def test_it_starts_the_job_as_the_beat_with_the_slot_key(calls: list[dict[str, Any]]) -> None:
    started = asyncio.run(
        runner.start_job_or_busy(PROJECT, 'sum_compact', 'sum_compact:1', params={'level': 'image'})
    )
    assert started is True
    assert isinstance(calls[0].pop('outbox'), jobs_service.Outbox)
    assert calls == [
        {
            'kind': 'sum_compact',
            'project': PROJECT,
            'params': {'level': 'image'},
            'parent_job_id': None,
            'requested_by': runner.BEAT_REQUESTER,
            'idempotency_key': 'sum_compact:1',
        }
    ]


def test_a_follow_up_names_its_parent_and_its_requester(calls: list[dict[str, Any]]) -> None:
    parent = uuid.uuid4()
    asyncio.run(
        runner.start_job_or_busy(PROJECT, 'k', 'k:1', requested_by='a-chain', parent_job_id=parent)
    )
    assert calls[0]['parent_job_id'] == parent
    assert calls[0]['requested_by'] == 'a-chain'


def test_a_busy_group_answers_false_and_any_other_refusal_propagates(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(
        runner, 'start_job', _recorder(calls, RequestRejectedError(409, {'error': 'job_busy'}))
    )
    assert asyncio.run(runner.start_job_or_busy(PROJECT, 'sum_compact', 'k')) is False
    monkeypatch.setattr(
        runner, 'start_job', _recorder(calls, RequestRejectedError(400, {'error': 'other'}))
    )
    with pytest.raises(RequestRejectedError):
        asyncio.run(runner.start_job_or_busy(PROJECT, 'sum_compact', 'k'))


def test_a_broker_that_is_away_leaves_a_project_job_queued_and_the_start_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_tx: list[bool] = []
    refused: list[bool] = []
    failed: list[uuid.UUID] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield SimpleNamespace(run_sync=run_sync)

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        open_tx.append(True)
        yield
        open_tx.pop()

    async def run_sync(fn: Any) -> Any:
        return fn(None)

    async def insert(_session: Any, kind: str, _project: Any, **_fields: Any) -> Any:
        job: Any = SimpleNamespace(id=uuid.uuid4(), kind=kind)
        return jobs_service.StartResult(job, True)

    def dispatch(_kind: str, _job_id: uuid.UUID) -> None:
        refused.append(bool(open_tx))
        raise task_queue.QueueUnavailableError('the broker does not answer')

    monkeypatch.setattr(runner, 'async_session_factory', lambda: session)
    for module in (runner, jobs_service):
        monkeypatch.setattr(module, 'project_tx', tx, raising=False)
    monkeypatch.setattr(jobs_service, '_insert', insert)
    monkeypatch.setattr(jobs_service, 'wake', lambda _project: None)
    monkeypatch.setattr(jobs_service.dispatching, 'dispatch', dispatch)
    monkeypatch.setattr(
        jobs_service, '_fail_after_commit', lambda _s, job_id, _m: failed.append(job_id)
    )

    assert asyncio.run(runner.start_job_or_busy(PROJECT, 'near_dup_score', 'k:broker', params={}))
    assert refused == [False], 'tried once, after the commit'
    assert failed == []


def test_new_only_answers_false_for_a_job_this_key_had_started_already(
    monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    async def start_job(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(created=False)

    monkeypatch.setattr(runner, 'start_job', start_job)
    assert asyncio.run(runner.start_job_or_busy(PROJECT, 'k', 'k:1')) is True
    assert asyncio.run(runner.start_job_or_busy(PROJECT, 'k', 'k:1', new_only=True)) is False
