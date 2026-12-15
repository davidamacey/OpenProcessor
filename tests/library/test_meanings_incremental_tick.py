"""The short-slot meanings tick starts one incremental build per library and slot, whichever ingest
route brought the photos (the run-end chain sees only photo runs).

Offline: the project list, the work-list read and the job queue are stubs. The exclusive group that
answers a running build with ``job_busy`` is the real queue's (``tests/periodic``, job service tests).
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.projects import new_project_record
from src.services.library.meanings import build
from src.services.periodic import library_meanings
from src.services.periodic.runner import TickProject
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from src.config.projects import ProjectRecord

SLOT = library_meanings.INCREMENTAL_SLOT_S
NOON = dt.datetime(2026, 12, 1, 12, 0, 5, tzinfo=dt.UTC)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_a: Any) -> None:
        return None


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, library_record: ProjectRecord) -> dict[str, Any]:
    state: dict[str, Any] = {
        'projects': [library_record],
        'waiting': True,
        'started': [],
        'busy': False,
        'asked': [],
    }

    async def for_each_project(
        _lock: int, body: Callable[[TickProject], Awaitable[object]], *, task: str
    ) -> None:
        state['task'] = task
        for record in state['projects']:
            await body(TickProject(uuid.uuid4(), record.slug, 1, record))

    async def wants(_session: Any, project: Any) -> bool:
        state['asked'].append(project)
        return bool(state['waiting'])

    async def start(project: Any, kind: str, key: str, **kwargs: Any) -> bool:
        state['started'].append((project, kind, key, kwargs))
        return not state['busy']

    monkeypatch.setattr(library_meanings, 'for_each_project', for_each_project)
    monkeypatch.setattr(library_meanings, 'wants_incremental_run', wants)
    monkeypatch.setattr(library_meanings, 'start_job_or_busy', start)
    monkeypatch.setattr(library_meanings, 'async_session_factory', lambda: _Session)
    return state


@pytest.mark.asyncio
async def test_a_library_with_photos_waiting_gets_one_build_keyed_by_library_and_slot(
    world: dict[str, Any], library_record: ProjectRecord
) -> None:
    await library_meanings.incremental_tick(NOON)

    assert [(kind, key) for _p, kind, key, _k in world['started']] == [
        (
            'library_meanings_build',
            f'library_meanings:{library_record.slug}:slot:{int(NOON.timestamp()) // SLOT}',
        )
    ]
    assert world['task'] == library_meanings.INCREMENTAL_TASK


@pytest.mark.asyncio
async def test_the_next_slot_has_its_own_key_and_a_redelivery_has_the_same_key(
    world: dict[str, Any],
) -> None:
    await library_meanings.incremental_tick(NOON)
    await library_meanings.incremental_tick(NOON + dt.timedelta(seconds=SLOT // 2 - 5))
    await library_meanings.incremental_tick(NOON + dt.timedelta(seconds=SLOT))

    keys = [key for _p, _kind, key, _k in world['started']]
    # the queue replays a repeated key (``created`` false), so a redelivered tick starts no second job
    assert keys[0] == keys[1]
    assert keys[1] != keys[2]


@pytest.mark.asyncio
async def test_meanings_off_or_nothing_waiting_starts_nothing(world: dict[str, Any]) -> None:
    world['waiting'] = False  # wants_incremental_run answers False for both: off, and all closed

    await library_meanings.incremental_tick(NOON)

    assert world['asked']
    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_running_build_is_a_busy_answer_not_an_error(world: dict[str, Any]) -> None:
    world['busy'] = True

    await library_meanings.incremental_tick(NOON)

    assert len(world['started']) == 1  # asked once; the busy answer ends the project's turn quietly


@pytest.mark.asyncio
async def test_a_workspace_project_is_not_asked(world: dict[str, Any]) -> None:
    world['projects'] = [new_project_record('cats', base_curation_config())]

    await library_meanings.incremental_tick(NOON)

    assert world['asked'] == []
    assert world['started'] == []


@dataclass
class _Cur:
    loaded: Any
    on: bool = True
    model: str | None = 'pe'


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {
        'cur': _Cur(loaded=SimpleNamespace(body={}, revision=1)),
        'newest': False,
        'events': False,
        'full_scans': 0,
        'window': None,
    }

    async def read_current(_session: Any, _project: Any) -> _Cur:
        return seen['cur']

    async def analyser(*_a: Any) -> int:
        return 7

    async def newest(_s: Any, _p: Any, *, window: int, vector_table: str, **_k: Any) -> bool:
        seen['window'] = window
        seen['table'] = vector_table
        return seen['newest']

    async def full_list(*_a: Any, **_k: Any) -> list[int]:
        seen['full_scans'] += 1
        return []

    async def events(*_a: Any, **_k: Any) -> list[int]:
        return [1] if seen['events'] else []

    async def space() -> Any:
        return SimpleNamespace(vector_table='vec.v1_f_plan')

    @asynccontextmanager
    async def tx(_s: Any, _p: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(build.status, 'read_current', read_current)
    monkeypatch.setattr(build, 'meanings_analyser', analyser)
    monkeypatch.setattr(build, 'frame_space', space)
    monkeypatch.setattr(build, 'newest_photo_waiting', newest)
    monkeypatch.setattr(build, 'photos_needing', full_list)
    monkeypatch.setattr(build.event_judge_work, 'waiting', events)
    monkeypatch.setattr(build, 'project_tx', tx)
    return seen


@pytest.mark.asyncio
async def test_the_short_read_looks_at_the_newest_photos_only_never_the_full_work_list(
    reads: dict[str, Any],
) -> None:
    reads['newest'] = True

    assert await build.wants_incremental_run(fake_session(_Session()), uuid.uuid4())
    assert reads['window'] == build.NEWEST_WINDOW
    assert reads['table'] == 'vec.v1_f_plan'
    assert reads['full_scans'] == 0


@pytest.mark.asyncio
async def test_the_short_read_is_false_with_meanings_off_no_document_or_nothing_waiting(
    reads: dict[str, Any],
) -> None:
    session: Any = _Session()
    assert not await build.wants_incremental_run(session, uuid.uuid4())  # all closed

    reads['newest'] = True
    reads['cur'] = _Cur(loaded=SimpleNamespace(body={}, revision=1), on=False)
    assert not await build.wants_incremental_run(session, uuid.uuid4())

    reads['cur'] = _Cur(loaded=None)  # the first load of the shipped set is the nightly tick's
    assert not await build.wants_incremental_run(session, uuid.uuid4())


@pytest.mark.asyncio
async def test_an_event_waiting_to_be_judged_also_starts_a_build(reads: dict[str, Any]) -> None:
    reads['events'] = True

    assert await build.wants_incremental_run(fake_session(_Session()), uuid.uuid4())
