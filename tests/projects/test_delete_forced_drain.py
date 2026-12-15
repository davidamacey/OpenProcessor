"""A forced delete cancels the project's jobs and waits for them; it never rolls back because a job
was slow to stop (w31 live walk: an auto-label started just before ``?force=true`` held past the
60 s drain window and the project came back ``active``)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.projects import ProjectRecord
from src.core.exceptions import RequestRejectedError
from src.services.projects import delete as delete_mod, lifecycle_checks
from src.services.projects.lifecycle_checks import JobRef
from tests._fake_args import fake_as


def _ref(job_id: str = 'job-1', kind: str = 'autolabel') -> JobRef:
    return JobRef(kind=kind, kind_label='Auto-label', id=job_id, label=job_id, started_at=None)


class _Jobs:
    """A job that ends ``stops_after_s`` after the delete asked it to stop."""

    def __init__(self, stops_after_s: float) -> None:
        self.stops_after_s = stops_after_s
        self.cancel_requests: list[list[str]] = []
        self._asked_at: float | None = None

    async def running(self, _record: Any) -> list[JobRef]:
        loop_now = asyncio.get_running_loop().time()
        if self._asked_at is not None and loop_now - self._asked_at >= self.stops_after_s:
            return []
        return [_ref()]

    async def cancel(self, _record: Any, job_ids: list[str]) -> None:
        self.cancel_requests.append(job_ids)
        if self._asked_at is None:
            self._asked_at = asyncio.get_running_loop().time()


@pytest.fixture
def slow_job(monkeypatch: pytest.MonkeyPatch) -> _Jobs:
    """The old fixed window is 0.05 s here; the job needs 0.3 s after the cancel."""
    jobs = _Jobs(stops_after_s=0.3)
    monkeypatch.setattr(lifecycle_checks, 'running_jobs', jobs.running)
    monkeypatch.setattr(delete_mod, '_cancel_jobs', jobs.cancel)
    monkeypatch.setattr(delete_mod, '_DELETE_DRAIN_TIMEOUT_SECONDS', 0.05)
    monkeypatch.setattr(delete_mod, '_FORCED_DRAIN_TIMEOUT_SECONDS', 5.0)
    monkeypatch.setattr(delete_mod, '_DELETE_DRAIN_POLL_SECONDS', 0.02)
    return jobs


def test_forced_drain_outwaits_the_plain_window(slow_job: _Jobs) -> None:
    record = fake_as(ProjectRecord, SimpleNamespace(slug='alpha', id=1))
    left = asyncio.run(delete_mod._wait_for_drain(record, timeout_s=5.0))
    assert left == []
    assert slow_job.cancel_requests[0] == ['job-1']


def test_drain_reports_what_is_left_when_the_window_ends(slow_job: _Jobs) -> None:
    record = fake_as(ProjectRecord, SimpleNamespace(slug='alpha', id=1))
    left = asyncio.run(delete_mod._wait_for_drain(record, timeout_s=0.05))
    assert [j.id for j in left] == ['job-1']


def test_drain_tells_the_caller_what_it_waits_for(slow_job: _Jobs) -> None:
    record = fake_as(ProjectRecord, SimpleNamespace(slug='alpha', id=1))
    told: list[list[str]] = []

    async def on_waiting(refs: list[JobRef]) -> None:
        told.append([r.id for r in refs])

    asyncio.run(delete_mod._wait_for_drain(record, timeout_s=5.0, on_waiting=on_waiting))
    assert told
    assert told[0] == ['job-1']


class _StopError(Exception):
    """Raised at the claim: everything before it ran, nothing irreversible did."""


@pytest.fixture
def finish_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """``delete_project_finish`` with the store and registry replaced, recording the repo calls."""
    calls: dict[str, list[str]] = {'repo': []}
    record = SimpleNamespace(slug='alpha', id=1, revision=3)

    async def get_row(_slug: str) -> Any:
        return record

    async def run_repo(what: str, *_args: Any, **_kw: Any) -> Any:
        calls['repo'].append(what)
        if what == 'claim a project delete':
            raise _StopError
        return record

    class _Registry:
        async def ensure_fresh(self) -> None:
            return None

        def retired_slugs(self) -> set[str]:
            return set()

    monkeypatch.setattr(delete_mod, 'get_row', get_row)
    monkeypatch.setattr(delete_mod, 'record_from_row', lambda row: row)
    monkeypatch.setattr(delete_mod, '_validate_delete_paths', lambda _record: None)
    monkeypatch.setattr(delete_mod, 'run_repo', run_repo)
    monkeypatch.setattr(delete_mod, 'get_project_registry', lambda: _Registry())
    return calls


def test_forced_finish_waits_for_a_slow_job_then_goes_on(
    slow_job: _Jobs, finish_env: dict[str, list[str]]
) -> None:
    with pytest.raises(_StopError):
        asyncio.run(delete_mod.delete_project_finish(slug='alpha', force=True))
    assert finish_env['repo'] == ['claim a project delete']


def test_unforced_finish_still_rolls_back_when_the_window_ends(
    slow_job: _Jobs, finish_env: dict[str, list[str]]
) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(delete_mod.delete_project_finish(slug='alpha'))
    assert raised.value.detail['error'] == 'project_busy'
    assert finish_env['repo'] == ['roll back a delete']


def test_forced_finish_that_cannot_stop_a_job_is_served_not_rolled_back(
    monkeypatch: pytest.MonkeyPatch, slow_job: _Jobs, finish_env: dict[str, list[str]]
) -> None:
    monkeypatch.setattr(delete_mod, '_FORCED_DRAIN_TIMEOUT_SECONDS', 0.1)
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(delete_mod.delete_project_finish(slug='alpha', force=True))
    detail = raised.value.detail
    assert detail['error'] == 'project_busy'
    assert 'waiting for' in detail['message']
    assert 'job-1' in detail['message']
    assert finish_env['repo'] == []
