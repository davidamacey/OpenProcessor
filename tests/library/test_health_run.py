"""The ``library_health`` job reads the folder sources before its checks (chapter 9, lane L-HR, gate fix).

"Check now" must report an unknown file without waiting for the hourly source scan, and two scans of one library
must never run at once: the health job and the scan job share one exclusive group.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from tenacity import wait_none

from src.clients.photo_path_errors import PhotoPathUnavailableError
from src.config.job_kinds.library_health import KINDS as HEALTH_KINDS
from src.config.job_kinds.library_source_scan import KINDS as SCAN_KINDS
from src.services.jobs import front_outage
from src.services.library import health_run
from src.tasks.runtime.context import JobResult
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID('3b1f0c52-7a4e-4f3b-9d0a-2c6e8a1b5d44')


def test_the_health_job_and_the_scan_job_share_one_exclusive_group() -> None:
    assert HEALTH_KINDS[0].exclusive_group is not None
    assert HEALTH_KINDS[0].exclusive_group == SCAN_KINDS[0].exclusive_group
    assert HEALTH_KINDS[0].exclusive_scope == SCAN_KINDS[0].exclusive_scope


class World:
    """The steps the job calls, each recording its turn."""

    def __init__(self, scan_result: JobResult) -> None:
        self.calls: list[str] = []
        self.scanned: list[Any] = []
        self.scan_result = scan_result

    @asynccontextmanager
    async def bound(self, _ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield PROJECT

    async def list_sources(self) -> list[Any]:
        return [
            SimpleNamespace(name='photos', backend='folder'),
            SimpleNamespace(name='bucket', backend='s3'),
        ]

    async def scan_sources(self, _ctx: Any, _client: Any, project: uuid.UUID, sources: Any) -> Any:
        self.calls.append('scan')
        self.scanned = [s.name for s in sources]
        assert project == PROJECT
        return self.scan_result

    async def check_project(self, _ctx: Any, project: uuid.UUID) -> JobResult:
        self.calls.append('check')
        assert project == PROJECT
        return JobResult({'checked': 3})


def _install(monkeypatch: pytest.MonkeyPatch, world: World) -> None:
    monkeypatch.setattr(health_run, 'bound_job_project', world.bound)
    monkeypatch.setattr(health_run, 'list_sources', world.list_sources)
    monkeypatch.setattr(health_run, 'get_photo_path_client', lambda: object())
    monkeypatch.setattr(health_run.source_scan, 'scan_sources', world.scan_sources)
    monkeypatch.setattr(health_run.health_report, 'check_project', world.check_project)


@pytest.mark.asyncio
async def test_the_folder_sources_are_read_before_the_checks_and_only_the_folder_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(JobResult({'missing': 0}))
    _install(monkeypatch, world)
    done = await health_run.run(fake_job_context(object()))
    assert world.calls == ['scan', 'check']
    assert world.scanned == ['photos']
    assert done.result == {'checked': 3}


@pytest.mark.asyncio
async def test_a_cancelled_scan_ends_the_job_before_the_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(JobResult({'cancelled': True}))
    _install(monkeypatch, world)
    done = await health_run.run(fake_job_context(object()))
    assert world.calls == ['scan']
    assert done.result == {'cancelled': True}


@pytest.mark.asyncio
async def test_the_health_job_waits_out_a_front_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(front_outage, 'FRONT_OUTAGE_WAIT', wait_none())
    world = World(JobResult({'scanned': 1}))
    real_scan = world.scan_sources
    failures = {'n': 2}

    async def flaky(*args: Any) -> Any:
        if failures['n']:
            failures['n'] -= 1
            raise PhotoPathUnavailableError('frame-engine host not resolvable')
        return await real_scan(*args)

    world.scan_sources = flaky  # type: ignore[assignment]
    _install(monkeypatch, world)
    result = await health_run.run(fake_job_context(SimpleNamespace(project_slug='p')))
    assert result.result == {'checked': 3}
    assert failures['n'] == 0
