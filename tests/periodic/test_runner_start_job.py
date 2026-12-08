"""``start_job_or_busy``: the one place a beat tick starts a job (near-duplicate ticks and the summary
compactor tick both call it)."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.periodic import runner


PROJECT = uuid.uuid4()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield 'session'

    monkeypatch.setattr(runner, 'async_session_factory', lambda: session)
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
