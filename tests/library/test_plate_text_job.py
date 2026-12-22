"""The library's plate job: when it does nothing, how it walks the two work lists and when it is started."""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.job_kinds import KINDS
from src.domain.queue_words import STAGES
from src.services.library import plate_job as job, plate_pass as passes
from src.tasks.runtime.context import JobResult, Paused, Yield
from tests._fake_args import fake_job_context, fake_region_text_rules


PROJECT = uuid.uuid4()
RUN = uuid.uuid4()
ROOT = Path(__file__).resolve().parents[2]


@dataclass
class _Ctx:
    resume_from: dict[str, Any] | None = None
    cancel: bool = False
    pause: bool = False
    slices_left: int | None = None
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    job_id: uuid.UUID = field(default_factory=uuid.uuid4)

    @asynccontextmanager
    async def session(self) -> Any:
        yield object()

    async def client(self, name: str) -> object:
        assert name == job.ENGINE_CLIENT
        return object()

    def cancelled(self) -> bool:
        return self.cancel

    def paused(self) -> bool:
        return self.pause

    def slice_due(self) -> bool:
        if self.slices_left is None:
            return False
        self.slices_left -= 1
        return self.slices_left <= 0

    async def checkpoint(self, cursor: dict[str, Any]) -> None:
        self.checkpoints.append({**cursor, 'counts': dict(cursor['counts'])})

    async def progress(self, *_a: object, **_k: object) -> None:
        return None


@dataclass
class _World:
    plates: bool = True
    installed: bool = True
    detected_only: list[bool] = field(default_factory=list)
    lists: dict[str, list[list[int]]] = field(
        default_factory=lambda: {'plate_boxes': [], 'plate_read': []}
    )
    found: list[list[int]] = field(default_factory=list)
    read: list[list[int]] = field(default_factory=list)
    opened: list[dict[str, Any]] = field(default_factory=list)
    finished: list[dict[str, int]] = field(default_factory=list)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    @asynccontextmanager
    async def bound(_ctx: object):
        yield PROJECT

    @contextmanager
    def no_pool(_pool: object):
        yield

    async def installed(_model: str) -> bool:
        return w.installed

    async def make_plan(_s: Any) -> passes.Plan:
        return passes.Plan(
            passes.LIBRARY_PLATE_PROFILE, fake_region_text_rules(object()), 1, 2, frozenset()
        )

    async def stage_on(_s: Any, _p: Any, kind: str, stage: str) -> bool:
        assert (kind, stage) == ('library', 'plates')
        return w.plates

    async def needing(
        _s: Any,
        _p: Any,
        *,
        kind: str,
        analyser_id: int,
        after_photo_key: int,
        limit: int,
        detected_only: bool,
    ) -> list[int]:
        w.detected_only.append(detected_only)
        later = [p for p in w.lists[kind] if p and p[0] > after_photo_key]
        return later[0] if later else []

    async def find(_ctx: Any, _p: Any, keys: list[int], _plan: Any, _c: Any) -> None:
        w.found.append(list(keys))

    async def read(_ctx: Any, _p: Any, keys: list[int], *_a: Any) -> None:
        w.read.append(list(keys))

    async def open_run(_s: Any, _p: Any, **k: Any) -> uuid.UUID:
        w.opened.append(k)
        return RUN

    async def finish_run(_s: Any, _p: Any, _r: Any, counts: dict[str, int]) -> bool:
        w.finished.append(dict(counts))
        return True

    async def no_frame_engine(_ctx: Any) -> None:
        return None

    for name, fake in {
        'bound_job_project': bound,
        'job_frame_engine_pool': no_pool,
        'job_model_pool': no_pool,
        'model_installed': installed,
        'photos_needing': needing,
        'open_run': open_run,
        'finish_run': finish_run,
        'model_pool_for_job': no_frame_engine,
    }.items():
        monkeypatch.setattr(job, name, fake)
    monkeypatch.setattr(job.processing_store, 'runs_stage', stage_on)
    monkeypatch.setattr(job.passes, 'make_plan', make_plan)
    monkeypatch.setattr(job.passes, 'find_plates', find)
    monkeypatch.setattr(job.passes, 'read_plates', read)
    return w


@pytest.mark.asyncio
async def test_with_the_plates_stage_off_the_job_does_nothing(world: _World) -> None:
    """The stage is off when the person turned plate reading off, the deployment did, or detection is off (a plate
    is found on a vehicle, and no vehicle is detected: the job must not settle a photo as "no vehicle", a nothing it
    never looked for)."""
    world.plates = False
    world.lists['plate_boxes'] = [[1, 2]]

    assert await job.run_job(fake_job_context(_Ctx())) == {'skipped': 1, 'stage_off': 1}
    assert world.found == []
    assert world.opened == []


@pytest.mark.asyncio
async def test_the_work_lists_leave_out_the_photos_stored_with_detection_off(
    world: _World,
) -> None:
    world.lists['plate_boxes'] = [[1]]
    world.lists['plate_read'] = [[1]]

    await job.run_job(fake_job_context(_Ctx()))

    assert world.detected_only
    assert all(world.detected_only)


@pytest.mark.asyncio
async def test_without_the_plate_detector_the_job_stores_no_nothing(world: _World) -> None:
    world.installed = False
    world.lists['plate_boxes'] = [[1, 2]]

    assert await job.run_job(fake_job_context(_Ctx())) == {'skipped': 1, 'detector_missing': 1}
    assert world.found == []
    assert world.opened == []


@pytest.mark.asyncio
async def test_the_boxes_are_searched_before_the_stored_ones_are_read_and_the_run_is_closed(
    world: _World,
) -> None:
    world.lists['plate_boxes'] = [[1, 2], [3]]
    world.lists['plate_read'] = [[1, 3]]

    counts = await job.run_job(fake_job_context(_Ctx()))

    assert isinstance(counts, dict)
    assert (world.found, world.read) == ([[1, 2], [3]], [[1, 3]])
    assert len(world.opened) == 1
    assert world.opened[0]['trigger'] == 'library_pass'
    assert world.finished == [counts]


@pytest.mark.asyncio
async def test_a_job_with_no_stored_plate_to_read_opens_no_run(world: _World) -> None:
    world.lists['plate_boxes'] = [[1]]

    await job.run_job(fake_job_context(_Ctx()))

    assert world.read == []
    assert world.opened == []


@pytest.mark.asyncio
async def test_a_sliced_job_resumes_after_the_last_page_it_closed(world: _World) -> None:
    world.lists['plate_boxes'] = [[1, 2], [3, 4], [5]]
    first = _Ctx(slices_left=1)

    outcome = await job.run_job(fake_job_context(first))

    assert isinstance(outcome, Yield)
    assert world.found == [[1, 2]]
    saved = first.checkpoints[-1]
    assert (saved['phase'], saved['after']) == ('boxes', 2)
    await job.run_job(fake_job_context(_Ctx(resume_from=saved)))
    assert world.found == [[1, 2], [3, 4], [5]]


@pytest.mark.asyncio
async def test_a_pause_and_a_cancel_end_the_delivery_at_a_page_boundary(world: _World) -> None:
    world.lists['plate_boxes'] = [[1]]

    assert isinstance(await job.run_job(fake_job_context(_Ctx(pause=True))), Paused)
    cancelled = await job.run_job(fake_job_context(_Ctx(cancel=True)))
    assert isinstance(cancelled, JobResult)
    assert world.found == []


def test_the_job_is_a_library_stage_on_the_pausable_library_queue() -> None:
    kind = KINDS['library_plates']
    stage = next(s for s in STAGES if s.job_kind == 'library_plates')

    assert (kind.queue, kind.pausable, kind.exclusive_group) == (
        'library',
        True,
        'region_text_write',
    )
    assert stage.ledger_kind == passes.READ_KIND


class _Scope:
    """An async context that opens nothing (a session, or a project transaction)."""

    def __init__(self, *_a: object) -> None:
        return None

    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.mark.asyncio
async def test_a_library_with_the_plates_stage_off_wants_no_run(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job, 'async_session_factory', lambda: _Scope)
    monkeypatch.setattr(job, 'project_tx', _Scope)
    world.plates = False
    assert await job.wants_run(PROJECT) is False


@pytest.mark.asyncio
async def test_only_a_library_whose_work_waits_starts_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[tuple[Any, ...]] = []

    async def start(*a: Any, **k: Any) -> bool:
        started.append((a, k))
        return True

    async def waits(_project: uuid.UUID) -> bool:
        return True

    kind = {'value': 'workspace'}
    monkeypatch.setattr(
        job, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(kind=kind['value']))
    )
    monkeypatch.setattr(job, 'start_job_or_busy', start)
    monkeypatch.setattr(job, 'wants_run', waits)

    assert await job.start_after_run(PROJECT, RUN) is False
    kind['value'] = 'library'
    assert await job.start_after_run(PROJECT, RUN) is True
    [(args, kwargs)] = started
    assert args == (PROJECT, 'library_plates', f'library_plates:run:{RUN}')
    assert kwargs['parent_job_id'] == RUN


def test_every_writer_of_whole_photo_text_starts_the_plate_pass() -> None:
    """A module that calls ``store_library`` writes whole-photo text lines. Each such job ends by starting the pass;
    a new writer must be added to the list and to its job's end."""
    writers = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / 'src').rglob('*.py')
        if re.search(r'\bstore_library\(', p.read_text()) and p.name != 'ingest_library.py'
    )

    assert writers == [
        'src/services/curation/ingest_index.py',
        'src/services/curation/reprocess_analysis.py',
    ]
    for ending in ('src/services/library/after_photo_run.py', 'src/tasks/jobs_a.py'):
        assert 'plate_job' in (ROOT / ending).read_text(), ending
    for run in ('src/tasks/jobs_c.py', 'src/services/phone/upload_process.py'):
        assert 'after_photo_run.start_follow_ups(' in (ROOT / run).read_text(), run
