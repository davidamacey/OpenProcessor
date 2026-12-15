"""A library's meanings build starts when its photo run ends and photos wait for it, so a photo that
arrives by day reaches the albums and memories without waiting for the night's build.

Offline: the job queue is a recorder and the ledger read is stubbed. Debouncing is the exclusive group
of the job kind (``job_busy`` answers ``False``), which the real queue enforces in
``tests/periodic`` and the job service tests.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.services.library.meanings import chain
from tests._fake_args import fake_job_context, fake_run


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord

PROJECT = uuid.uuid4()
RUN = uuid.uuid4()


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    async def start(project_id: Any, kind: str, key: str, **kwargs: Any) -> bool:
        calls.append((project_id, kind, key, kwargs))
        return True

    monkeypatch.setattr(chain, 'start_job_or_busy', start)
    return calls


def _waiting(monkeypatch: pytest.MonkeyPatch, answer: bool) -> None:
    async def wants(_project: Any) -> bool:
        return answer

    monkeypatch.setattr(chain, 'photos_wait', wants)


@pytest.mark.asyncio
async def test_a_run_end_with_photos_waiting_starts_one_build_keyed_by_the_run(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _waiting(monkeypatch, True)

    assert await chain.start_after_run(PROJECT, RUN)

    assert started == [
        (
            PROJECT,
            'library_meanings_build',
            f'library_meanings:run:{RUN}',
            {'requested_by': chain.REQUESTER, 'parent_job_id': RUN},
        )
    ]


@pytest.mark.asyncio
async def test_two_runs_back_to_back_start_one_build_while_the_first_is_live(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord
) -> None:
    _waiting(monkeypatch, True)
    live: list[str] = []

    async def start(_project: Any, kind: str, key: str, **_k: Any) -> bool:
        if live:
            return False  # the exclusive group answers job_busy
        live.append(key)
        return True

    monkeypatch.setattr(chain, 'start_job_or_busy', start)

    first = await chain.start_after_run(PROJECT, uuid.uuid4())
    second = await chain.start_after_run(PROJECT, uuid.uuid4())

    assert (first, second) == (True, False)
    assert len(live) == 1


@pytest.mark.asyncio
async def test_a_library_with_nothing_waiting_or_meanings_off_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _waiting(monkeypatch, False)

    assert not await chain.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_a_workspace_project_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, workspace_record: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    from src.config.project_context import bind_project

    _waiting(monkeypatch, True)
    with bind_project(workspace_record):
        assert not await chain.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_the_read_is_wants_run_in_one_session(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    async def wants_run(_session: Any, project: Any) -> bool:
        seen.append(project)
        return True

    class _Session:
        async def __aenter__(self) -> _Session:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

    monkeypatch.setattr(chain, 'wants_run', wants_run)
    monkeypatch.setattr(chain, 'async_session_factory', lambda: _Session)

    assert await chain.photos_wait(PROJECT)
    assert seen == [PROJECT]


@pytest.mark.asyncio
async def test_the_run_end_hook_asks_for_the_build_and_a_failed_start_does_not_fail_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import OperationalError

    from src.services.library import stack_chain
    from src.services.library.metadata import chain as metadata_chain, face_regions, motion_photos
    from src.services.library.people import chain as people_chain
    from src.tasks import jobs_c

    asked: list[str] = []

    async def other(_project: Any, _run: Any) -> bool:
        raise OperationalError('select 1', {}, OSError('database down'))

    async def meanings(_project: Any, run: Any) -> bool:
        asked.append(str(run))
        return True

    for module in (metadata_chain, people_chain, stack_chain, face_regions, motion_photos):
        monkeypatch.setattr(module, 'start_after_run', other)
    monkeypatch.setattr(chain, 'start_after_run', meanings)

    class _Ctx:
        project_id = PROJECT
        job_id = RUN

    await jobs_c._start_after_library_run(fake_job_context(_Ctx()))

    assert asked == [str(RUN)]


class _Ctx:
    def __init__(self) -> None:
        self.progress_calls = 0

    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any) -> None:
        self.progress_calls += 1


def _drain_world(
    monkeypatch: pytest.MonkeyPatch, passes: list[list[list[int]]], closes: dict[int, int]
) -> list[list[int]]:
    """``passes[n]`` are the batches the work list yields on its nth read; ``closes`` the photos a
    batch closes by its first key (a photo with no vector closes none)."""
    from src.services.library.meanings import build

    built: list[list[int]] = []
    reads = iter(passes)

    async def work_list(_run: Any, _only: Any) -> Any:
        for batch in next(reads, []):
            yield batch

    async def build_batch(_run: Any, batch: list[int]) -> Any:
        built.append(batch)
        return build.BatchCounts(closes[batch[0]])

    monkeypatch.setattr(build, '_work_list', work_list)
    monkeypatch.setattr(build, 'build_batch', build_batch)
    return built


@pytest.mark.asyncio
async def test_a_photo_that_arrives_while_the_build_runs_is_taken_by_the_same_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library.meanings import build

    built = _drain_world(monkeypatch, [[[1, 2]], [[3]], []], {1: 2, 3: 1})

    totals = await build.drain(fake_run(object()), None, fake_job_context(_Ctx()))

    assert built == [[1, 2], [3]]
    assert totals.photos == 3


@pytest.mark.asyncio
async def test_a_pass_that_closes_nothing_ends_the_job_so_a_photo_with_no_vector_cannot_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library.meanings import build

    reads = [[[9]]] * 50  # a photo with no vector is on the work list at every read
    built = _drain_world(monkeypatch, reads, {9: 0})

    totals = await build.drain(fake_run(object()), None, fake_job_context(_Ctx()))

    assert built == [[9]]
    assert totals.photos == 0


@pytest.mark.asyncio
async def test_a_job_that_names_its_photos_reads_the_work_list_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library.meanings import build

    built = _drain_world(monkeypatch, [[[1]], [[2]]], {1: 1, 2: 1})

    await build.drain(fake_run(object()), [1], fake_job_context(_Ctx()))

    assert built == [[1]]
