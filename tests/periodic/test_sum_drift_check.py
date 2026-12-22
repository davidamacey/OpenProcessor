"""``op.periodic.sum_drift_check``: the hourly tick asks for one recount job a UTC day, so a host that restarts
daily still recounts, and one that stays up does not recount every hour. The job takes the projects one at a
time, so the recount holds one worker slot (offline: recorders)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.job_kinds import KINDS
from src.services.periodic import sum_compact
from src.services.periodic.runner import PeriodicTickError


FIRST, SECOND = uuid.UUID(int=7), uuid.UUID(int=8)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, str, str]]:
    calls: list[tuple[Any, str, str]] = []

    async def start(project_id: uuid.UUID | None, kind: str, key: str) -> bool:
        calls.append((project_id, kind, key))
        return True

    monkeypatch.setattr(sum_compact, 'start_job_or_busy', start)
    return calls


@pytest.mark.asyncio
async def test_the_ticks_of_one_day_ask_with_one_key_and_the_next_day_with_another(
    started: list[tuple[Any, str, str]],
) -> None:
    for now in (86400.0 * 5 + 10, 86400.0 * 5 + 3610, 86400.0 * 6 + 10):
        await sum_compact.drift_tick(now=now)

    keys = [key for _, _, key in started]
    assert [(project, kind) for project, kind, _ in started] == [(None, 'sum_drift_check')] * 3
    assert keys[0] == keys[1] != keys[2]


def test_only_one_drift_check_is_active_in_the_deployment() -> None:
    kind = KINDS['sum_drift_check']
    assert (kind.project_scope, kind.exclusive_group) == ('deployment', 'sum_drift_check')


class _Ctx:
    project_id = None

    def __init__(self) -> None:
        self.done: list[tuple[int, int]] = []

    def cancelled(self) -> bool:
        return False

    async def progress(self, done: int, total: int, *_: Any) -> None:
        self.done.append((done, total))


@pytest.fixture
def recounts(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'asked': [], 'broken': set()}
    projects = [
        SimpleNamespace(id=FIRST, slug='p7', record=SimpleNamespace(slug='p7')),
        SimpleNamespace(id=SECOND, slug='p8', record=SimpleNamespace(slug='p8')),
    ]

    async def rebuild(_factory: Any, project: uuid.UUID) -> dict[int, int]:
        state['asked'].append(project)
        if project in state['broken']:
            raise OSError('gone')
        return {1: 0, 2: 3}

    monkeypatch.setattr(sum_compact, 'read_tick_projects', lambda: projects)
    monkeypatch.setattr(sum_compact.repo, 'rebuild_tallies', rebuild)
    monkeypatch.setattr(sum_compact, 'async_session_factory', lambda: object())
    return state


@pytest.mark.asyncio
async def test_the_job_recounts_every_project_and_reports_the_keys_it_corrected(
    recounts: dict[str, Any],
) -> None:
    ctx: Any = _Ctx()
    result = await sum_compact.drift_run(ctx)

    assert recounts['asked'] == [FIRST, SECOND]
    assert result == {'projects': 2, 'corrected': {'p7': {'2': 3}, 'p8': {'2': 3}}}
    assert ctx.done == [(1, 2), (2, 2)]


@pytest.mark.asyncio
async def test_one_projects_failure_does_not_stop_the_others_and_fails_the_job(
    recounts: dict[str, Any],
) -> None:
    recounts['broken'].add(FIRST)
    ctx: Any = _Ctx()

    with pytest.raises(PeriodicTickError, match='p7'):
        await sum_compact.drift_run(ctx)

    assert recounts['asked'] == [FIRST, SECOND]
