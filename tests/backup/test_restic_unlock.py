"""A repository a killed worker left locked is unlocked before the next job uses it (chapter 11 gate, run 2).

``restic unlock`` "removes stale locks that have been created by other restic processes" and leaves a lock a live
process holds; only ``--remove-all`` removes those too
(https://restic.readthedocs.io/en/stable/manual_rest.html, the ``unlock`` command; ``cmd/restic/cmd_unlock.go``).
The product never passes ``--remove-all``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.clients.restic import RepositoryLockedError, ResticClient
from src.db.repos.backup_targets import TargetRow
from src.services.backup import retention, verify
from tests._fake_args import fake_as
from tests.backup.test_restic_client import Harness


if TYPE_CHECKING:
    from pathlib import Path

NOW = dt.datetime(2026, 12, 3, 19, 1, tzinfo=dt.UTC)


def test_unlock_runs_the_plain_command_so_only_stale_locks_go(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.play({'unlock': {'stdout': ['successfully removed 1 locks']}})
    h.client.unlock(timeout_s=60)
    [call] = h.calls()
    assert call['argv'][0] == 'unlock'
    assert '--remove-all' not in call['argv']
    assert call['env']['RESTIC_PASSWORD_FILE'].endswith('password')


def test_a_repository_that_cannot_be_locked_for_the_unlock_is_the_locked_error(
    tmp_path: Path,
) -> None:
    h = Harness(tmp_path)
    h.play({'unlock': {'exit': 11, 'stderr': ['unable to create lock in backend']}})
    with pytest.raises(RepositoryLockedError):
        h.client.unlock(timeout_s=60)


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def unlock(self, *, timeout_s: float) -> None:
        self.calls.append('unlock')

    def check(self, *, timeout_s: float, read_data_subset: tuple[int, int]) -> None:
        self.calls.append('check')

    def snapshots(self, *, timeout_s: float, tags: Any = ()) -> list[Any]:
        return []

    def forget(self, policy: Any, *, timeout_s: float) -> Any:
        self.calls.append('forget')
        return SimpleNamespace(removed=(), kept_count=1)

    def forget_snapshots(self, snapshots: Any, *, timeout_s: float) -> None:
        self.calls.append('forget_snapshots')

    def prune(self, *, timeout_s: float) -> None:
        self.calls.append('prune')


def test_a_verify_unlocks_the_repository_before_it_reads_it() -> None:
    client = _Recorder()
    verify.check_repository(fake_as(ResticClient, client), (1, 28), NOW)
    assert client.calls == ['unlock', 'check']


def test_a_prune_unlocks_the_repository_before_it_forgets() -> None:
    client = _Recorder()

    async def reconciled(_client: Any, _key: int, /) -> Any:
        return SimpleNamespace(forgotten=0)

    target = SimpleNamespace(target_key=1, keep_daily=7, keep_weekly=4, keep_monthly=6)
    asyncio.run(retention.prune(fake_as(TargetRow, target), client, reconcile=reconciled))
    assert client.calls == ['unlock', 'forget', 'prune']
