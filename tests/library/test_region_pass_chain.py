"""The photo plate pass and the video follow-up pass hand over to each other (plan 15 section 4.4).

Both are in the exclusive group ``region_text_write``, so a pass cannot start the other while it runs: the start would
answer ``job_busy`` and the other pass would wait for a trigger that may never come. The task wrapper calls the hook
once the job's terminal state is written, so the group is free. No database: the starts and the work lists are
recorders; the group's own rule is tested in ``tests/region_text/test_jobs_exclusive.py``."""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.job_kinds import KINDS
from src.domain import job_states as js
from src.services.library import plate_job, region_chain as chain
from src.services.library.video import objects_job
from src.tasks.runtime.job_task import Ended


PROJECT = uuid.uuid4()
JOB = uuid.uuid4()


class _World:
    def __init__(self) -> None:
        self.waiting: dict[str, bool] = {plate_job.JOB_KIND: False, objects_job.JOB_KIND: False}
        self.busy = False
        self.starts: list[dict[str, Any]] = []
        self.asked: list[str] = []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    def wants(kind: str) -> Any:
        async def asked(_project: uuid.UUID) -> bool:
            w.asked.append(kind)
            return w.waiting[kind]

        return asked

    async def start(project: uuid.UUID, kind: str, key: str, **kw: Any) -> bool:
        w.starts.append({'project': project, 'kind': kind, 'key': key, **kw})
        return not w.busy

    for kind in (plate_job.JOB_KIND, objects_job.JOB_KIND):
        next_kind, _ = chain.SUCCESSOR[kind]
        monkeypatch.setitem(chain.SUCCESSOR, kind, (next_kind, wants(next_kind)))
    monkeypatch.setattr(chain, 'start_job_or_busy', start)
    return w


def test_the_two_passes_are_in_one_exclusive_group_which_is_why_they_cannot_start_each_other() -> (
    None
):
    plate, video = KINDS[plate_job.JOB_KIND], KINDS[objects_job.JOB_KIND]
    assert plate.exclusive_group == video.exclusive_group is not None
    assert plate.exclusive_scope == video.exclusive_scope == ''


def test_each_pass_is_followed_by_the_other() -> None:
    assert chain.SUCCESSOR[plate_job.JOB_KIND][0] == objects_job.JOB_KIND
    assert chain.SUCCESSOR[objects_job.JOB_KIND][0] == plate_job.JOB_KIND


@pytest.mark.asyncio
async def test_the_plate_pass_ending_starts_the_video_pass_when_it_waits(world: _World) -> None:
    world.waiting[objects_job.JOB_KIND] = True
    started = await chain.start_successor(PROJECT, plate_job.JOB_KIND, JOB)
    assert started == objects_job.JOB_KIND
    (start,) = world.starts
    assert (start['project'], start['kind'], start['parent_job_id']) == (
        PROJECT,
        objects_job.JOB_KIND,
        JOB,
    )
    assert start['key'] == f'{objects_job.JOB_KIND}:after:{JOB}'


@pytest.mark.asyncio
async def test_the_video_pass_ending_starts_the_plate_pass_when_it_waits(world: _World) -> None:
    world.waiting[plate_job.JOB_KIND] = True
    assert await chain.start_successor(PROJECT, objects_job.JOB_KIND, JOB) == plate_job.JOB_KIND
    assert world.starts[0]['kind'] == plate_job.JOB_KIND


@pytest.mark.asyncio
async def test_nothing_is_started_when_the_other_pass_has_no_work(world: _World) -> None:
    assert await chain.start_successor(PROJECT, plate_job.JOB_KIND, JOB) is None
    assert world.starts == []
    assert world.asked == [objects_job.JOB_KIND]


@pytest.mark.asyncio
async def test_a_group_that_is_busy_again_is_not_an_error(world: _World) -> None:
    world.waiting[objects_job.JOB_KIND] = True
    world.busy = True
    assert await chain.start_successor(PROJECT, plate_job.JOB_KIND, JOB) is None
    assert len(world.starts) == 1


@pytest.mark.asyncio
async def test_a_kind_outside_the_pair_starts_nothing(world: _World) -> None:
    assert await chain.start_successor(PROJECT, 'plate_text_purge', JOB) is None
    assert world.asked == []


def _ended(
    status: str, kind: str = plate_job.JOB_KIND, project: uuid.UUID | None = PROJECT
) -> Ended:
    return Ended(JOB, project, 'lib', kind, status)


@pytest.fixture
def hook(monkeypatch: pytest.MonkeyPatch, world: _World) -> list[tuple[uuid.UUID, str, uuid.UUID]]:
    """The wrapper's hook with the project binding and the engine frame replaced; what it asked the chain to start."""
    asked: list[tuple[uuid.UUID, str, uuid.UUID]] = []

    async def start(project: uuid.UUID, kind: str, job: uuid.UUID) -> str | None:
        asked.append((project, kind, job))
        return None

    registry = SimpleNamespace(
        ensure_fresh=_async_none, get=lambda slug: SimpleNamespace(slug=slug)
    )

    @contextmanager
    def bound(_record: object) -> Any:
        yield

    monkeypatch.setattr(chain, 'start_successor', start)
    monkeypatch.setattr(chain, 'get_project_registry', lambda: registry)
    monkeypatch.setattr(chain, 'bind_project', bound)
    monkeypatch.setattr(chain, 'system_actor', lambda _why: bound(None))
    monkeypatch.setattr(chain, 'run_with_tick_engine', lambda awaitable, _name: awaitable)
    return asked


async def _async_none() -> None:
    return None


@pytest.mark.parametrize('status', [js.COMPLETED, js.COMPLETED_WITH_ERRORS])
def test_a_pass_that_completed_hands_over(hook: list[Any], status: str) -> None:
    chain.after_pass(_ended(status))
    assert hook == [(PROJECT, plate_job.JOB_KIND, JOB)]


@pytest.mark.parametrize('status', [js.FAILED, js.CANCELLED, js.PAUSED, js.INTERRUPTED, js.QUEUED])
def test_a_pass_that_did_not_complete_hands_over_nothing(hook: list[Any], status: str) -> None:
    chain.after_pass(_ended(status))
    assert hook == []


def test_a_job_with_no_project_hands_over_nothing(hook: list[Any]) -> None:
    chain.after_pass(_ended(js.COMPLETED, project=None))
    assert hook == []


def test_a_start_that_cannot_be_made_does_not_fail_the_finished_pass(
    monkeypatch: pytest.MonkeyPatch, hook: list[Any]
) -> None:
    from src.core.exceptions import RequestRejectedError

    async def refused(*_a: object) -> str | None:
        raise RequestRejectedError(503, {'error': 'queue_unavailable'})

    monkeypatch.setattr(chain, 'start_successor', refused)
    chain.after_pass(_ended(js.COMPLETED))
