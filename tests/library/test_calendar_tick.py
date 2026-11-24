"""The 15-minute calendar tick: one sync job per account that can sync, once per time slot."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _calendar_fakes import PROJECT, FakeTx
from _calendar_sync_fakes import SyncRepo

from src.config.advisory_locks import LIBRARY_CALENDAR_SYNC
from src.services.periodic import library_calendar as tick_module


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.repo = SyncRepo()
        self.started: list[tuple[uuid.UUID, str, str, dict[str, str] | None]] = []
        self.locks: list[int] = []
        self.kind = 'library'

        @asynccontextmanager
        async def session() -> AsyncIterator[Any]:
            yield object()

        async def start(
            project: uuid.UUID, kind: str, key: str, *, params: dict[str, str] | None = None
        ) -> bool:
            self.started.append((project, kind, key, params))
            return True

        async def each(lock_class: int, body: Any, *, task: str) -> str:
            self.locks.append(lock_class)
            await body(SimpleNamespace(id=PROJECT, record=SimpleNamespace(kind=self.kind)))
            return task

        monkeypatch.setattr(tick_module, 'repo', self.repo)
        monkeypatch.setattr(tick_module, 'for_each_project', each)
        monkeypatch.setattr(tick_module, 'start_job_or_busy', start)
        monkeypatch.setattr(tick_module, 'project_tx', FakeTx())
        monkeypatch.setattr(tick_module, 'async_session_factory', lambda: session)

    def account(self, name: str, **over: Any) -> Any:
        row = self.repo.put_account(
            name, **{k: over.pop(k) for k in ('provider', 'status') if k in over}
        )
        if over.get('secret', True):
            self.repo.secrets[row.account_key] = (b'sealed', 'k')
        if over.get('enabled_source', True):
            self.repo.add_source(row.account_key, name)
        return row

    def tick(self, now: float = 1_000_000.0) -> None:
        asyncio.run(tick_module.tick(now))


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


def test_each_account_that_can_sync_gets_one_job_with_its_id(world: World) -> None:
    a, b = world.account('a@example.org'), world.account('b@example.org')
    world.tick()
    assert {p['account_id'] for *_, p in world.started if p} == {
        str(a.account_id),
        str(b.account_id),
    }
    assert {(project, kind) for project, kind, _, _ in world.started} == {
        (PROJECT, 'library_calendar_sync')
    }


def test_the_tick_runs_under_the_calendar_lock(world: World) -> None:
    world.tick()
    assert world.locks == [LIBRARY_CALENDAR_SYNC]


def test_the_key_carries_the_account_and_the_fifteen_minute_slot(world: World) -> None:
    a = world.account('a@example.org')
    world.tick(now=900.0 * 7 + 5)
    world.tick(now=900.0 * 7 + 800)
    world.tick(now=900.0 * 8)
    keys = [k for _, _, k, _ in world.started]
    assert (
        keys
        == [
            f'library_calendar_sync:{a.account_id}:7',
            f'library_calendar_sync:{a.account_id}:7',  # the same slot: the broker's idempotency key makes it one job
            f'library_calendar_sync:{a.account_id}:8',
        ]
    )


@pytest.mark.parametrize(
    'over',
    [
        {'status': 'needs_reauth'},
        {'status': 'disabled'},
        {'provider': 'ics_file'},
        {'secret': False},
        {'enabled_source': False},
    ],
)
def test_an_account_that_cannot_sync_is_left_alone(world: World, over: dict[str, Any]) -> None:
    world.account('x@example.org', **over)
    world.tick()
    assert world.started == []


def test_a_workspace_project_is_skipped(world: World) -> None:
    world.account('a@example.org')
    world.kind = 'workspace'
    world.tick()
    assert world.started == []
