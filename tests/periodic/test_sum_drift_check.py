"""``op.periodic.sum_drift_check``: the hourly tick asks for one recount job a project and UTC day, so a host that
restarts daily still recounts, and one that stays up does not recount every hour (offline: recorders)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.periodic import sum_compact


PROJECT = uuid.UUID(int=7)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, str, str]]:
    calls: list[tuple[Any, str, str]] = []

    async def start(project_id: uuid.UUID, kind: str, key: str) -> bool:
        calls.append((project_id, kind, key))
        return True

    project = SimpleNamespace(id=PROJECT, slug='p7')
    monkeypatch.setattr(sum_compact, 'read_tick_projects', lambda: [project])
    monkeypatch.setattr(sum_compact, 'start_job_or_busy', start)
    return calls


@pytest.mark.asyncio
async def test_the_ticks_of_one_day_ask_with_one_key_and_the_next_day_with_another(
    started: list[tuple[Any, str, str]],
) -> None:
    for now in (86400.0 * 5 + 10, 86400.0 * 5 + 3610, 86400.0 * 6 + 10):
        await sum_compact.drift_tick(now=now)

    keys = [key for _, _, key in started]
    assert [(project, kind) for project, kind, _ in started] == [(PROJECT, 'sum_drift_check')] * 3
    assert keys[0] == keys[1] != keys[2]


@pytest.mark.asyncio
async def test_the_job_recounts_its_project_and_reports_the_keys_it_corrected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[uuid.UUID] = []

    async def rebuild(_factory: Any, project: uuid.UUID) -> dict[int, int]:
        asked.append(project)
        return {1: 0, 2: 3}

    monkeypatch.setattr(sum_compact.repo, 'rebuild_tallies', rebuild)
    monkeypatch.setattr(sum_compact, 'async_session_factory', lambda: object())

    ctx: Any = SimpleNamespace(project_id=PROJECT)
    result = await sum_compact.drift_run(ctx)

    assert asked == [PROJECT]
    assert result == {'corrected': {'2': 3}}
