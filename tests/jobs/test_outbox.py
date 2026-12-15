"""``start_job(outbox=...)`` and ``Outbox.send``: the row goes into the caller's open transaction,
and the wake-up and the message go out only when the caller sends them after the commit."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.jobs import JobRow
from src.services.jobs import service
from tests._fake_args import fake_as, fake_session


PROJECT = uuid.uuid4()


@pytest.mark.asyncio
async def test_an_outbox_start_needs_a_project() -> None:
    with pytest.raises(ValueError, match='outbox'):
        await service.start_job(
            fake_session(object()),
            'cluster_run',
            None,
            outbox=service.Outbox(),
        )


@pytest.mark.asyncio
async def test_send_wakes_once_and_dispatches_each_job_then_forgets_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    woken: list[Any] = []
    sent: list[Any] = []

    async def dispatch(
        _session: Any, _project: Any, job: Any, *, fail_on_broker_error: bool
    ) -> None:
        assert fail_on_broker_error is False, 'a committed row is left to the reaper, not failed'
        sent.append(job)

    monkeypatch.setattr(service, 'wake', woken.append)
    monkeypatch.setattr(service, '_dispatch_after_commit', dispatch)
    jobs = [SimpleNamespace(id=uuid.uuid4()) for _ in range(3)]
    outbox = service.Outbox()
    for job in jobs:
        outbox.add(fake_as(JobRow, job))
    await outbox.send(fake_session(object()), PROJECT)
    await outbox.send(fake_session(object()), PROJECT)
    assert sent == jobs
    assert woken == [PROJECT]


@pytest.mark.asyncio
async def test_an_empty_outbox_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    woken: list[Any] = []
    monkeypatch.setattr(service, 'wake', woken.append)
    await service.Outbox().send(fake_session(object()), PROJECT)
    assert woken == []
