"""``op.periodic.class_rename_repair``: it reads what the upgrade left, starts one rebuild an hour for
each project whose repaired names no rebuild has read, and starts nothing once there is none."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.class_rename_repair import STATEMENT_LIMIT_S
from src.services.periodic import class_rename_repair as tick
from src.tasks.periodic import _TICK


NOW = dt.datetime(2026, 1, 1, 10, 20, tzinfo=dt.UTC)
WAITING, DONE = uuid.uuid4(), uuid.uuid4()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'due': {WAITING}, 'locked': False, 'scans': [], 'started': []}

    @contextlib.asynccontextmanager
    async def tick_lock(_lock_class: int, _obj: int = 0) -> Any:
        yield not state['locked']

    def scan(transaction: Any, **options: Any) -> tuple[Any, bool]:
        assert transaction is tick.every_project
        state['scans'].append(options)
        return SimpleNamespace(batches=0), True

    async def for_each_project(_lock_class: int, body: Any, *, task: str) -> None:
        assert task == tick.TASK
        for project_id in (WAITING, DONE):
            await body(SimpleNamespace(id=project_id))

    async def start_job_or_busy(project_id: uuid.UUID, kind: str, key: str) -> bool:
        state['started'].append((project_id, kind, key))
        return True

    monkeypatch.setattr(tick, 'tick_lock', tick_lock)
    monkeypatch.setattr(tick.rename_repair, 'scan', scan)
    monkeypatch.setattr(tick, 'every_project', lambda: contextlib.nullcontext(None))
    monkeypatch.setattr(tick.repo, 'unrebuilt_projects', lambda _conn: list(state['due']))
    monkeypatch.setattr(tick, 'for_each_project', for_each_project)
    monkeypatch.setattr(tick, 'start_job_or_busy', start_job_or_busy)
    return state


@pytest.mark.asyncio
async def test_only_a_project_with_names_waiting_gets_a_rebuild_one_key_an_hour(
    world: dict[str, Any],
) -> None:
    for at in (NOW, NOW + dt.timedelta(minutes=30), NOW + dt.timedelta(hours=1)):
        await tick.tick(now=at)
    assert world['started'] == [
        (WAITING, 'fold_rebuild', 'class_rename:2026010110'),
        (WAITING, 'fold_rebuild', 'class_rename:2026010110'),  # the same key: one job
        (WAITING, 'fold_rebuild', 'class_rename:2026010111'),
    ]


@pytest.mark.asyncio
async def test_it_reads_within_the_ticks_limit_and_waits_an_hour_to_read_again(
    world: dict[str, Any],
) -> None:
    await tick.tick(now=NOW)
    assert world['scans'] == [{'budget_s': tick.BUDGET_S, 'settle_s': tick.READ_AGAIN_AFTER_S}]
    assert _TICK['soft_time_limit'] > tick.BUDGET_S + STATEMENT_LIMIT_S
    assert tick.READ_AGAIN_AFTER_S == 3600


@pytest.mark.asyncio
async def test_with_no_name_waiting_or_another_tick_reading_nothing_starts(
    world: dict[str, Any],
) -> None:
    world['due'] = set()
    assert await tick.tick(now=NOW) is None
    world['due'], world['locked'] = {WAITING}, True
    assert await tick.tick(now=NOW) is None
    assert (world['started'], len(world['scans'])) == ([], 1)
