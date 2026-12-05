"""A library's people appear on their own: a full grouping run starts when the library has faces and
no finished full run, when enough faces no person holds have built up since the last one, and once
when the last one was made under other grouping rules.

Offline: the job queue is a recorder and the database reads are stubbed; the statements are planned in
``tests/db/test_library_people_plans.py``. Human decisions survive a run started this way because it
is the same job with the same (empty) parameters the route starts (``test_people.py`` holds the rules).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import person_faces
from src.db.repos.analysers import FACE_GROUPING_CONFIG
from src.services.library import settings
from src.services.library.people import chain, face_thumbs


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.config.projects import ProjectRecord

PROJECT = uuid.uuid4()
RUN = uuid.uuid4()
NOW = 1_000_000_000.0
HOUR = int(NOW // chain.RETRY_S)


def _state(*, faces: bool = True, mark: int | None = None, unheld: int = 0) -> chain.GroupingState:
    return chain.GroupingState(faces=faces, last_full_run_mark=mark, unheld_since=unheld)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    async def start(project_id: Any, kind: str, key: str, **kwargs: Any) -> bool:
        calls.append((project_id, kind, key, kwargs))
        return True

    monkeypatch.setattr(chain, 'start_job_or_busy', start)
    return calls


def _reads(monkeypatch: pytest.MonkeyPatch, state: chain.GroupingState) -> list[bool]:
    asked: list[bool] = []

    async def read(_project: Any, *, count_growth: bool) -> chain.GroupingState:
        asked.append(count_growth)
        return state

    monkeypatch.setattr(chain, 'read_state', read)
    return asked


# --- the rule ------------------------------------------------------------------------------------


def test_faces_and_no_finished_full_run_asks_for_the_first_run() -> None:
    assert chain.reason(_state()) == 'first'


def test_a_library_without_faces_asks_for_nothing() -> None:
    assert chain.reason(_state(faces=False)) is None


def test_a_finished_full_run_asks_for_nothing_below_the_threshold() -> None:
    assert chain.reason(_state(mark=500, unheld=chain.REGROUP_UNHELD_FACES - 1)) is None


def test_unheld_faces_at_the_threshold_ask_for_a_run() -> None:
    assert chain.reason(_state(mark=500, unheld=chain.REGROUP_UNHELD_FACES)) == 'grown'


def test_a_full_run_made_under_other_grouping_rules_asks_for_a_run() -> None:
    old = chain.GroupingState(True, 500, 0, current_method=False)
    assert chain.reason(old) == 'method'
    off = chain.GroupingState(True, 500, 0, faces_on=False, current_method=False)
    assert chain.reason(off) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('recorded', 'current'),
    [(None, False), ('0' * 64, False), (FACE_GROUPING_CONFIG, True)],
)
async def test_the_state_compares_the_last_runs_grouping_digest_with_todays(
    monkeypatch: pytest.MonkeyPatch, recorded: str | None, current: bool
) -> None:
    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    @asynccontextmanager
    async def session() -> AsyncIterator[None]:
        yield

    async def values(_session: Any, _project: Any) -> Any:
        return settings.LibraryValues()

    async def last(_session: Any, _project: Any, kind: str) -> person_faces.FullRun:
        assert kind == 'library_people_group'
        return person_faces.FullRun(500, recorded)

    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    monkeypatch.setattr(chain, 'project_tx', no_tx)
    monkeypatch.setattr(chain, 'async_session_factory', lambda: session)
    monkeypatch.setattr(settings, 'read_values', values)
    monkeypatch.setattr(chain.person_faces, 'last_full_run', last)
    state = await chain.read_state(PROJECT, count_growth=False)
    assert (state.last_full_run_mark, state.current_method) == (500, current)
    assert chain.reason(state) == (None if current else 'method')


# --- after a photo run ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_library_run_end_with_faces_and_no_full_run_starts_one_keyed_by_the_run(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    asked = _reads(monkeypatch, _state())

    assert await chain.start_after_run(PROJECT, RUN)

    assert started == [
        (
            PROJECT,
            'library_people_group',
            f'library_people_group:run:{RUN}',
            {'requested_by': chain.REQUESTER, 'parent_job_id': RUN},
        )
    ]
    assert asked == [False], 'the end of a run needs the first-run rule only'


@pytest.mark.asyncio
async def test_a_run_end_with_a_finished_full_run_or_no_faces_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _reads(monkeypatch, _state(mark=10))
    assert not await chain.start_after_run(PROJECT, RUN)
    _reads(monkeypatch, _state(faces=False))
    assert not await chain.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_a_workspace_project_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, workspace_record: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    from src.config.project_context import bind_project

    _reads(monkeypatch, _state())
    with bind_project(workspace_record):
        assert not await chain.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_a_busy_people_group_is_not_an_error(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord
) -> None:
    async def busy(*_a: Any, **_k: Any) -> bool:
        return False

    monkeypatch.setattr(chain, 'start_job_or_busy', busy)
    _reads(monkeypatch, _state())
    assert not await chain.start_after_run(PROJECT, RUN)


# --- on the tick ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_tick_starts_the_first_run_with_a_key_that_repeats_for_an_hour(
    monkeypatch: pytest.MonkeyPatch, started: list[tuple[Any, ...]]
) -> None:
    _reads(monkeypatch, _state())

    assert await chain.start_on_tick(PROJECT, 'memories', NOW, count_growth=False)
    assert await chain.start_on_tick(PROJECT, 'memories', NOW + 15, count_growth=False)

    keys = {c[2] for c in started}
    assert keys == {f'library_people_group:first:memories:{HOUR}'}, (
        'a run that failed is not started again every 15 s: the same key answers the same job'
    )


@pytest.mark.asyncio
async def test_the_tick_starts_a_run_when_unheld_faces_have_built_up(
    monkeypatch: pytest.MonkeyPatch, started: list[tuple[Any, ...]]
) -> None:
    asked = _reads(monkeypatch, _state(mark=900, unheld=chain.REGROUP_UNHELD_FACES + 5))

    assert await chain.start_on_tick(PROJECT, 'memories', NOW, count_growth=True)

    assert started == [
        (PROJECT, 'library_people_group', f'library_people_group:grown:memories:900:{HOUR}', {})
    ]
    assert asked == [True]


@pytest.mark.asyncio
async def test_the_tick_groups_a_library_again_once_after_the_grouping_rules_change(
    monkeypatch: pytest.MonkeyPatch, started: list[tuple[Any, ...]]
) -> None:
    _reads(monkeypatch, chain.GroupingState(True, 900, 0, current_method=False))

    assert await chain.start_on_tick(PROJECT, 'memories', NOW, count_growth=False)
    assert await chain.start_on_tick(PROJECT, 'memories', NOW + 15, count_growth=False)

    config = FACE_GROUPING_CONFIG[:16]
    assert {c[2] for c in started} == {f'library_people_group:method:memories:{config}:{HOUR}'}


@pytest.mark.asyncio
async def test_the_tick_does_not_count_growth_off_its_slot(
    monkeypatch: pytest.MonkeyPatch, started: list[tuple[Any, ...]]
) -> None:
    asked = _reads(monkeypatch, _state(mark=900, unheld=0))

    assert not await chain.start_on_tick(PROJECT, 'memories', NOW, count_growth=False)

    assert asked == [False]
    assert started == []


@pytest.mark.asyncio
async def test_a_busy_group_is_retried_by_the_next_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter([False, True])
    keys: list[str] = []

    async def start(_project: Any, _kind: str, key: str, **_k: Any) -> bool:
        keys.append(key)
        return next(answers)

    monkeypatch.setattr(chain, 'start_job_or_busy', start)
    _reads(monkeypatch, _state())

    assert not await chain.start_on_tick(PROJECT, 'memories', NOW, count_growth=False)
    assert await chain.start_on_tick(PROJECT, 'memories', NOW + 15, count_growth=False)
    assert len(set(keys)) == 1, 'a busy answer made no job, so the next tick may use the same key'


# --- the tick of the assignment starts the people chain ------------------------------------------


@pytest.mark.asyncio
async def test_the_assignment_tick_checks_each_library_for_a_full_run(
    monkeypatch: pytest.MonkeyPatch, library_record: ProjectRecord
) -> None:
    from contextlib import asynccontextmanager

    from src.services.periodic import library_person_assign as tick_module

    project = SimpleNamespace(id=PROJECT, slug='memories', record=library_record, lock_key=1)
    workspace = SimpleNamespace(
        id=uuid.uuid4(),
        slug='w',
        record=SimpleNamespace(kind='workspace'),
        lock_key=2,
    )

    @asynccontextmanager
    async def lock(*_a: Any):
        yield True

    asked: list[tuple[Any, ...]] = []

    async def on_tick(project_id: Any, slug: str, now: float, *, count_growth: bool) -> bool:
        asked.append((project_id, slug, count_growth))
        return True

    async def waiting(_project: Any) -> bool:
        return False

    cut_for: list[tuple[Any, str]] = []

    async def cut_tiles(project_id: Any, slug: str, _now: float) -> bool:
        cut_for.append((project_id, slug))
        return False

    monkeypatch.setattr(tick_module, 'tick_lock', lock)
    monkeypatch.setattr(tick_module, 'read_tick_projects', lambda: [project, workspace])
    monkeypatch.setattr(tick_module, 'has_pending', waiting)
    monkeypatch.setattr(chain, 'start_on_tick', on_tick)
    monkeypatch.setattr(face_thumbs, 'start_on_tick', cut_tiles)

    on_slot = float(tick_module.ASSIGN_SLOT_S * chain.GROWTH_CHECK_SLOTS * 1000)
    report = await tick_module.tick(now=on_slot)
    await tick_module.tick(now=on_slot + tick_module.ASSIGN_SLOT_S)

    assert asked == [(PROJECT, 'memories', True), (PROJECT, 'memories', False)]
    assert cut_for == [(PROJECT, 'memories'), (PROJECT, 'memories')]
    assert report.done == ['memories']
