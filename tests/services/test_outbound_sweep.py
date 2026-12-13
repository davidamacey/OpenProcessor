"""The job ``outbound_sweep`` and its daily tick (plan 15 section 4.10): files before rows, older revisions and idle or
failed copies, resumable pages, and a tick that starts one job per library per day."""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.outbound_copies import SweepRow
from src.domain.redaction import FAILED_KEEP_DAYS, OUTBOUND_KEEP_UNUSED_DAYS
from src.services.periodic import outbound_tick
from src.services.privacy import outbound_sweep


PROJECT = uuid.uuid4()


def _row(n: int, cursor: Any = None) -> SweepRow:
    return SweepRow(n, uuid.UUID(int=n), f'{n:032x}', n if cursor is None else cursor)


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.order: list[str] = []
        self.older: list[list[SweepRow]] = []
        self.idle: list[list[SweepRow]] = []
        self.asked: list[tuple[str, Any]] = []
        self.revision = 4
        self.cancel_after: int | None = None
        monkeypatch.setattr(outbound_sweep, 'copies', SimpleNamespace(
            older_revision_page=self._older, idle_page=self._idle, delete_copies=self._delete, EPOCH=0,
        ))  # fmt: skip
        monkeypatch.setattr(outbound_sweep.privacy_policies, 'read_policy', self._policy)
        monkeypatch.setattr(outbound_sweep, 'bound_job_project', self._bound)
        monkeypatch.setattr(outbound_sweep, 'build_rooted_store', lambda _r: self)
        monkeypatch.setattr(outbound_sweep, 'storage_root_paths', dict)
        monkeypatch.setattr(outbound_sweep, 'current_project_key', lambda: 5)

    async def _policy(self, _s: Any, _p: Any) -> Any:
        return SimpleNamespace(revision=self.revision)

    async def _older(self, _s: Any, _p: Any, current: int, *, after: Any) -> list[SweepRow]:
        self.asked.append(('older', (current, after)))
        return self.older.pop(0) if self.older else []

    async def _idle(
        self, _s: Any, _p: Any, *, unused_before: Any, failed_before: Any, after: Any
    ) -> list[SweepRow]:
        self.asked.append(('idle', (unused_before, failed_before, after)))
        return self.idle.pop(0) if self.idle else []

    async def _delete(self, _s: Any, _p: Any, keys: Any) -> int:
        self.order.append(f'rows:{list(keys)}')
        return len(keys)

    def delete_prefix(self, prefix: str) -> int:
        self.order.append(f'files:{prefix.rsplit("/", 1)[1]}')
        return 1

    @contextlib.asynccontextmanager
    async def _bound(self, _ctx: Any) -> Any:
        yield PROJECT

    def ctx(self) -> Any:
        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield None

        calls = {'n': 0}

        def cancelled() -> bool:
            calls['n'] += 1
            return self.cancel_after is not None and calls['n'] > self.cancel_after

        return SimpleNamespace(session=session, cancelled=cancelled, job_id=uuid.uuid4())


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


@pytest.mark.asyncio
async def test_each_page_has_its_files_removed_before_its_rows(world: World) -> None:
    world.older = [[_row(1), _row(2)]]
    result = await outbound_sweep.run_sweep_job(world.ctx())
    assert result.result == {'older_revision': 2, 'idle_or_failed': 0}
    assert world.order == [
        f'files:{uuid.UUID(int=1).hex}',
        f'files:{uuid.UUID(int=2).hex}',
        'rows:[1, 2]',
    ]


@pytest.mark.asyncio
async def test_a_page_is_followed_from_the_cursor_of_its_last_row_and_ends_on_an_empty_page(
    world: World,
) -> None:
    world.older = [[_row(1, 2), _row(2, 3)], [_row(3, 4)]]
    await outbound_sweep.run_sweep_job(world.ctx())
    older = [a for kind, a in world.asked if kind == 'older']
    assert [a[1] for a in older] == [(0, 0), (3, 2), (4, 3)]
    assert all(a[0] == 4 for a in older)  # the project's current revision


@pytest.mark.asyncio
async def test_idle_and_failed_copies_are_walked_with_the_two_cutoffs(world: World) -> None:
    world.idle = [[_row(5)]]
    result = await outbound_sweep.run_sweep_job(world.ctx())
    assert result.result == {'older_revision': 0, 'idle_or_failed': 1}
    unused, failed, after = next(a for kind, a in world.asked if kind == 'idle')
    assert (failed - unused).days == OUTBOUND_KEEP_UNUSED_DAYS - FAILED_KEEP_DAYS
    assert after == (0, 0)


@pytest.mark.asyncio
async def test_a_project_with_no_privacy_row_sweeps_against_revision_zero(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(_s: Any, _p: Any) -> None:
        return None

    monkeypatch.setattr(outbound_sweep.privacy_policies, 'read_policy', none)
    await outbound_sweep.run_sweep_job(world.ctx())
    assert world.asked[0] == ('older', (0, (0, 0)))


@pytest.mark.asyncio
async def test_a_cancel_stops_between_pages(world: World) -> None:
    world.older = [[_row(1)], [_row(2)], [_row(3)]]
    world.cancel_after = 1
    result = await outbound_sweep.run_sweep_job(world.ctx())
    assert result.result is not None
    assert result.result['older_revision'] == 1


@pytest.mark.asyncio
async def test_the_daily_tick_starts_one_job_per_library_and_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[tuple[Any, str, str]] = []

    async def start(project: Any, kind: str, key: str, **_kw: Any) -> bool:
        started.append((project, kind, key))
        return True

    async def each(_lock: int, body: Any, *, task: str) -> Any:
        assert task == 'op.periodic.outbound_sweep'
        for slug, kind in (('photos', 'library'), ('cars', 'workspace')):
            await body(SimpleNamespace(id=PROJECT, slug=slug, record=SimpleNamespace(kind=kind)))

    monkeypatch.setattr(outbound_tick, 'start_job_or_busy', start)
    monkeypatch.setattr(outbound_tick, 'for_each_project', each)
    await outbound_tick.tick(now=3 * 86_400 + 5)
    await outbound_tick.tick(now=3 * 86_400 + 80_000)
    assert started == [(PROJECT, 'outbound_sweep', 'outbound_sweep:photos:3')] * 2
