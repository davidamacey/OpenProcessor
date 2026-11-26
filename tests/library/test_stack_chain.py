"""A library's photo stacks are first built when its photo run ends: one image-level
``near_dup_score`` when the library has no current run, keyed by the ending run.

Offline: the job queue is a recorder and the database read is stubbed. The same start against the
real queue and run table is ``tests/periodic/test_near_dup_ticks.py`` (database tier).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest

from src.services.library import stack_chain as chain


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


def _needs(monkeypatch: pytest.MonkeyPatch, answer: bool) -> None:
    async def needs(_project: Any) -> bool:
        return answer

    monkeypatch.setattr(chain, 'needs_first_build', needs)


@pytest.mark.asyncio
async def test_a_run_end_of_a_library_with_no_stacks_starts_the_first_build_keyed_by_the_run(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _needs(monkeypatch, True)

    assert await chain.start_after_run(PROJECT, RUN)

    assert started == [
        (
            PROJECT,
            'near_dup_score',
            f'near_dup_first_build:run:{RUN}',
            {
                'params': {'level': 'image'},
                'requested_by': chain.REQUESTER,
                'parent_job_id': RUN,
            },
        )
    ]


@pytest.mark.asyncio
async def test_a_library_that_was_built_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _needs(monkeypatch, False)

    assert not await chain.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_the_same_run_twice_asks_for_one_job_by_one_key(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    _needs(monkeypatch, True)

    await chain.start_after_run(PROJECT, RUN)
    await chain.start_after_run(PROJECT, RUN)

    assert len({key for _p, _k, key, _kw in started}) == 1


@pytest.mark.asyncio
async def test_a_workspace_project_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, workspace_record: ProjectRecord, started: list[tuple[Any, ...]]
) -> None:
    from src.config.project_context import bind_project

    _needs(monkeypatch, True)
    with bind_project(workspace_record):
        assert not await chain.start_after_run(PROJECT, RUN)
    assert started == []


@pytest.mark.asyncio
async def test_a_busy_group_is_not_an_error(
    monkeypatch: pytest.MonkeyPatch, bound_library: ProjectRecord
) -> None:
    async def busy(*_a: Any, **_k: Any) -> bool:
        return False

    monkeypatch.setattr(chain, 'start_job_or_busy', busy)
    _needs(monkeypatch, True)
    assert not await chain.start_after_run(PROJECT, RUN)
