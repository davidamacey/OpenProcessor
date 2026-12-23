"""``stop_active_job``: a caller that removes a job's files waits until the job has ended."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fixtures.job_rows import deployment_session, sql

from src.core.exceptions import RequestRejectedError
from src.db.engine import get_sync_engine
from src.db.repos import jobs as repo
from src.services.jobs import stop
from src.services.models import model_export_jobs


pytestmark = [
    pytest.mark.db,
    pytest.mark.asyncio,
    pytest.mark.usefixtures('bound_async_engine', 'job_env', 'wakes', 'producer'),
]


async def _start(name: str) -> repo.JobRow:
    started = await model_export_jobs.start_export(
        served_name=name,
        source_file=Path(f'/app/pytorch_models/{name}.pt'),
        max_batch=16,
        auto_load=False,
        new_version=True,
    )
    return started.job


def _claim(job: repo.JobRow) -> repo.JobRow:
    with deployment_session(get_sync_engine()) as session:
        claimed = repo.claim(session, job.id, 'a-worker', 120)
    assert isinstance(claimed, repo.Claimed)
    return claimed.job


def _status(pg: Any, job: repo.JobRow) -> tuple[str, str | None]:
    [row] = sql(pg, 'SELECT status, cancel_requested_by FROM jobs WHERE id = %s', job.id)
    return row


async def _stop(name: str) -> bool:
    return await stop.stop_active_job('model_export', name, None, requested_by='model_delete')


async def test_no_active_job_is_nothing_to_stop() -> None:
    assert await _stop('nojobatall') is False


async def test_a_queued_job_is_cancelled_at_once(pg) -> None:
    job, other = await _start('stopqueued'), await _start('stopother')
    assert await _stop('stopqueued') is True
    assert _status(pg, job) == ('cancelled', 'model_delete')
    assert _status(pg, other) == ('queued', None)


async def test_a_running_job_is_told_to_stop_and_waited_for(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stop, 'POLL_S', 0.02)
    job = _claim(await _start('stoprunning'))
    waiting = asyncio.create_task(_stop('stoprunning'))
    await asyncio.sleep(0.3)
    assert not waiting.done(), 'the worker still runs the job'
    assert _status(pg, job) == ('cancelling', 'model_delete')
    with deployment_session(get_sync_engine()) as session:
        assert repo.finish(
            session, job.id, job.fencing_token, status='cancelled', outcome='cancelled'
        )
    assert await asyncio.wait_for(waiting, 10) is True


async def test_a_job_that_does_not_stop_is_a_409(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stop, 'POLL_S', 0.02)
    monkeypatch.setattr(stop, 'STOP_TIMEOUT_S', 0.1)
    job = _claim(await _start('stopstuck'))
    with pytest.raises(RequestRejectedError) as refused:
        await _stop('stopstuck')
    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'job_busy'
    assert refused.value.detail['active_job_id'] == str(job.id)
