"""Retention thins whole runs: what the policy keeps of a repository, driven through the real client against
``restic_repo_fake.py``. That a real restic does the same is a wave check on a real repository."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.clients.restic import ResticClient, ResticRepo
from src.db.repos.backup_run_rows import RunRows
from src.db.repos.backup_targets import TargetRow
from src.services.backup import retention
from tests._fake_args import fake_as


FAKE = Path(__file__).with_name('restic_repo_fake.py')


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.snapshots: list[dict[str, Any]] = []
        self.run_ids: dict[str, uuid.UUID] = {}
        (root / 'password').write_text('pw\n', encoding='utf-8')
        self.client = ResticClient(
            ResticRepo(str(root), root / 'password', root / 'cache'), binary=str(FAKE)
        )

    def _add(self, run_id: uuid.UUID, when: dt.datetime, tag: str, path: str) -> str:
        number = len(self.snapshots) + 1
        snapshot_id = hashlib.sha256(str(number).encode()).hexdigest()  # as restic: random prefixes
        self.snapshots.append(
            {
                'id': snapshot_id,
                'time': when.isoformat(),
                'tags': ['op', f'run:{run_id}', tag],
                'paths': [path],
                'hostname': 'op',
                'data': [f'{tag}-{number}'],
            }
        )
        return snapshot_id

    def run(self, day: int, hour: int = 3, *, failed: bool = False) -> dict[str, Any]:
        """The snapshots of one run: the first file pass, the dump, the last pass (its manifest folder is the
        job's own, as in 0.7.0) and, for a failed run, the marker."""
        run_id = uuid.uuid4()
        start = dt.datetime(2026, 12, day, hour, tzinfo=dt.UTC)
        made = {
            'first': self._add(run_id, start, 'files', '/data/store'),
            'db': self._add(run_id, start + dt.timedelta(minutes=1), 'db', '/op.dump'),
            'last': self._add(
                run_id, start + dt.timedelta(minutes=2), 'files', f'/scratch/jobs/{run_id}/manifest'
            ),
        }
        if failed:
            made['marker'] = self._add(
                run_id, start + dt.timedelta(minutes=3), 'failed', f'/scratch/failed-{run_id}'
            )
        self.run_ids[made['db']] = run_id
        return made

    def id_of(self, made: dict[str, Any]) -> uuid.UUID:
        return self.run_ids[made['db']]

    def step_clock_back(self, made: dict[str, Any]) -> None:
        """The last pass of a run stamped before its dump, as when the host's clock is set back inside it."""
        [last] = [s for s in self.snapshots if s['id'] == made['last']]
        last['time'] = '2026-11-30T00:00:00+00:00'

    def save(self) -> None:
        state = {
            'snapshots': self.snapshots,
            'blobs': [b for s in self.snapshots for b in s['data']],
        }
        (self.root / 'state.json').write_text(json.dumps(state), encoding='utf-8')

    def state(self) -> dict[str, Any]:
        return json.loads((self.root / 'state.json').read_text(encoding='utf-8'))

    def ids(self) -> set[str]:
        return {s['id'] for s in self.state()['snapshots']}


def prune(
    repo: Repo,
    *,
    keep_daily: int = 2,
    good: set[uuid.UUID] | None = None,
    failed: set[uuid.UUID] | None = None,
) -> None:
    async def reconcile(_client: Any, _target_key: int) -> Any:
        return SimpleNamespace(added=0, forgotten=0)

    target = SimpleNamespace(target_key=1, keep_daily=keep_daily, keep_weekly=0, keep_monthly=0)
    repo.save()
    rows = RunRows(frozenset(good or ()), frozenset(failed or ()))
    asyncio.run(
        retention.prune(fake_as(TargetRow, target), repo.client, rows=rows, reconcile=reconcile)
    )


def of(*runs: dict[str, Any]) -> set[str]:
    return {snapshot for run in runs for snapshot in run.values()}


def test_a_later_failed_run_does_not_push_the_days_good_backup_out(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    good = repo.run(1, 3)
    repo.run(1, 10, failed=True)
    prune(repo)
    assert repo.ids() == of(good)


def test_a_failed_run_without_a_marker_is_removed_because_its_row_says_so(
    tmp_path: Path,
) -> None:
    repo = Repo(tmp_path)
    good = repo.run(1, 3)
    unmarked = repo.run(1, 10)
    prune(repo, failed={repo.id_of(unmarked)})
    assert repo.ids() == of(good)


def test_a_run_its_row_says_succeeded_is_never_removed_as_no_restore_point(
    tmp_path: Path,
) -> None:
    repo = Repo(tmp_path)
    only = repo.run(1)
    repo.step_clock_back(only)
    prune(repo, good={repo.id_of(only)})
    assert repo.ids() == of(only)


def test_a_run_with_no_row_whose_clock_stepped_back_is_kept(tmp_path: Path) -> None:
    """A new install, or a restored database older than the run, has no row to say it succeeded."""
    repo = Repo(tmp_path)
    only = repo.run(1)
    repo.step_clock_back(only)
    prune(repo)
    assert repo.ids() == of(only)


def test_a_killed_run_its_row_says_failed_does_not_take_the_days_good_backups_place(
    tmp_path: Path,
) -> None:
    repo = Repo(tmp_path)
    good = repo.run(1, 3)
    killed = repo.run(1, 10)
    prune(repo, failed={repo.id_of(killed)})
    assert repo.ids() == of(good)


def test_a_run_that_stopped_after_its_dump_does_not_count_as_the_days_backup(
    tmp_path: Path,
) -> None:
    repo = Repo(tmp_path)
    good = repo.run(1, 3)
    killed = repo.run(1, 10)
    repo.snapshots = [s for s in repo.snapshots if s['id'] != killed['last']]
    prune(repo)
    assert repo.ids() == of(good)


def test_every_pass_of_a_thinned_run_goes_and_its_data_with_it(tmp_path: Path) -> None:
    """The last pass has paths of its own in every run, so a rule grouped by paths never thins it."""
    repo = Repo(tmp_path)
    runs = [repo.run(day) for day in range(1, 6)]
    prune(repo)
    assert repo.ids() == of(*runs[-2:])
    assert len(repo.state()['blobs']) == len(repo.ids())


def test_the_prune_leaves_no_unused_data_behind(tmp_path: Path) -> None:
    """restic's default lets 5% of a repository stay unused, so an erased file could stay readable."""
    repo = Repo(tmp_path)
    repo.run(1)
    prune(repo)
    calls = [
        json.loads(line)['argv']
        for line in (tmp_path / 'calls.jsonl').read_text(encoding='utf-8').splitlines()
    ]
    assert ['prune', '--max-unused', '0'] in calls
