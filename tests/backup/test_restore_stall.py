"""The stall tick ``backup_maintenance``: it sends the restore's executor when the journal stopped moving, or when a
prepare died before it wrote one; the executor then takes the dead prepare back."""

from __future__ import annotations

import asyncio
import datetime as dt
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain import backup_policy as policy
from src.domain.maintenance import RestoreJournal
from src.services.backup import maintenance_writer as writer, restore, swap
from src.services.periodic import backup_maintenance
from src.utils import maintenance_state


if TYPE_CHECKING:
    from pathlib import Path

RUN_ID = '5d0f3c1a-7e2b-4a69-9c84-1b6e2d7f0a35'
WRITTEN = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.UTC)


@pytest.fixture
def sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        backup_maintenance.task_queue,
        'enqueue',
        lambda name, *, job_id: calls.append((name, job_id)),
    )
    return calls


def _journal(step: int) -> RestoreJournal:
    return RestoreJournal(
        run_id=RUN_ID,
        target_id='9a4c2e71-3b8d-4f06-8e15-c7d0b2a6f394',
        stamp='20261201030000',
        step=step,
        restore_db='openprocessor_restore_20261201030000',
        before_db='openprocessor_before_20261201030000',
        updated_at=WRITTEN.isoformat(),
    )


def _tick(at: dt.datetime) -> bool:
    return asyncio.run(backup_maintenance.tick(at))


def test_no_maintenance_file_sends_nothing(sent: list[tuple[str, str]]) -> None:
    assert not _tick(WRITTEN + dt.timedelta(hours=1))
    assert sent == []


def test_a_journal_that_moved_recently_sends_nothing(sent: list[tuple[str, str]]) -> None:
    writer.enter('offline', 'restore', RUN_ID, journal=_journal(4))
    state = maintenance_state.load(maintenance_state.state_path())
    assert state is not None
    journal = state.journal
    assert journal is not None
    moved = dt.datetime.fromisoformat(journal.updated_at)
    assert not _tick(moved + dt.timedelta(seconds=policy.EXECUTOR_STALL_S - 1))
    assert sent == []


def test_a_stalled_journal_sends_the_executor_again(sent: list[tuple[str, str]]) -> None:
    writer.enter('offline', 'restore', RUN_ID, journal=_journal(4))
    state = maintenance_state.load(maintenance_state.state_path())
    assert state is not None
    journal = state.journal
    assert journal is not None
    moved = dt.datetime.fromisoformat(journal.updated_at)
    assert _tick(moved + dt.timedelta(seconds=policy.EXECUTOR_STALL_S))
    assert sent == [(swap.SWAP_TASK, RUN_ID)]


def _job_is(
    monkeypatch: pytest.MonkeyPatch, status: str | None, lease_ends: dt.datetime | None = None
) -> None:
    """The prepare's job row in the live database (``None``: there is none)."""
    row = None if status is None else SimpleNamespace(status=status, lease_expires_at=lease_ends)

    async def job(_run_id: Any) -> Any:
        return row

    monkeypatch.setattr(backup_maintenance, '_job', job)


def test_a_prepare_still_running_has_no_journal_and_sends_nothing(
    sent: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    writer.enter('read_only', 'restore', RUN_ID)
    _job_is(monkeypatch, 'running', WRITTEN + dt.timedelta(seconds=1))
    assert not _tick(WRITTEN)
    assert sent == []


@pytest.mark.parametrize(
    ('status', 'lease_ends'),
    [
        ('running', WRITTEN - dt.timedelta(seconds=1)),
        ('interrupted', None),
        ('failed', None),
    ],
)
def test_a_prepare_that_died_before_its_journal_sends_the_executor(
    sent: list[tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    lease_ends: dt.datetime | None,
) -> None:
    writer.enter('read_only', 'restore', RUN_ID)
    _job_is(monkeypatch, status, lease_ends)
    assert _tick(WRITTEN)
    assert sent == [(swap.SWAP_TASK, RUN_ID)]


def test_an_offline_restore_has_no_job_row_and_is_left_to_its_command(
    sent: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    writer.enter('read_only', 'restore', RUN_ID)
    _job_is(monkeypatch, None)
    assert not _tick(WRITTEN + dt.timedelta(days=1))
    assert sent == []


def test_the_executor_takes_a_dead_prepare_back(sent: list[tuple[str, str]]) -> None:
    writer.enter('read_only', 'restore', RUN_ID)
    held = maintenance_state.load(maintenance_state.state_path())
    assert held is not None
    assert held.state.since is not None
    dropped: list[str] = []
    requeued: list[dt.datetime] = []
    assert restore.take_back_dead_prepare(RUN_ID, lambda: dropped.append('copy'), requeued.append)
    assert dropped == ['copy']
    assert maintenance_state.load(maintenance_state.state_path()) is None
    # the jobs the dead prepare's drain paused are only known by when the maintenance began
    assert requeued == [dt.datetime.fromisoformat(held.state.since)]


def test_the_executor_leaves_maintenance_even_when_the_copy_cannot_be_dropped(
    sent: list[tuple[str, str]],
) -> None:
    writer.enter('read_only', 'restore', RUN_ID)

    def refuse() -> None:
        raise OSError('the database server is not answering')

    requeued: list[dt.datetime] = []
    with pytest.raises(OSError, match='not answering'):
        restore.take_back_dead_prepare(RUN_ID, refuse, requeued.append)
    assert maintenance_state.load(maintenance_state.state_path()) is None
    assert len(requeued) == 1


@pytest.mark.parametrize(('run_id', 'journal'), [('another-run', None), (RUN_ID, _journal(0))])
def test_the_executor_takes_back_only_its_own_prepare_without_a_journal(
    sent: list[tuple[str, str]], run_id: str, journal: RestoreJournal | None
) -> None:
    writer.enter('read_only', 'restore', RUN_ID, journal=journal)
    dropped: list[str] = []
    requeued: list[dt.datetime] = []
    assert not restore.take_back_dead_prepare(
        run_id, lambda: dropped.append('copy'), requeued.append
    )
    assert dropped == requeued == []
    assert maintenance_state.load(maintenance_state.state_path()) is not None


def test_the_tick_runs_while_the_install_is_held(sent: list[tuple[str, str]]) -> None:
    from src.utils.maintenance_state import tick_held

    writer.enter('offline', 'restore', RUN_ID, journal=_journal(4))
    assert not tick_held('backup_maintenance')
    assert backup_maintenance.TASK == 'op.periodic.backup_maintenance'
