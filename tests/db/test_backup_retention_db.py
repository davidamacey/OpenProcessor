"""Retention against a real PostgreSQL: after a prune over forty days of nightly backups, the restore points the
index lists are the ones the policy keeps, and ``backup_runs`` equals the repository's snapshots (chapter 11 bar of
the schedule-and-retention lane; the offline tests of ``test_schedule_retention.py`` use rows made by hand).

The repository is a stand-in that applies ``--keep-daily`` the way restic documents it ("the last snapshot of each
of the last N days that have one"; https://restic.readthedocs.io/en/stable/060_forget.html) so the expectation is
computed apart from the code under test; the real ``restic forget --dry-run`` over a repository is the live gate's.
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _typed_fakes import as_target_row

from src.clients.restic import Snapshot
from src.services.backup import reconcile, retention


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = [pytest.mark.db, pytest.mark.asyncio]

DAYS = 40
KEEP_DAILY = 14
FIRST_NIGHT = dt.datetime(2026, 10, 20, 3, 0, tzinfo=dt.UTC)


class Repository:
    """Nightly runs of ``db`` and ``files`` snapshots; ``forget`` keeps the dumps of the newest run of each of the
    last days, as the policy over ``--tag db`` does."""

    def __init__(self) -> None:
        self.snapshots_list: list[Snapshot] = []
        self.runs: dict[uuid.UUID, dt.datetime] = {}
        for night in range(DAYS):
            run = uuid.uuid4()
            when = FIRST_NIGHT + dt.timedelta(days=night)
            self.runs[run] = when
            for kind, minute in (('files', 0), ('db', 5), ('files', 8)):
                self.snapshots_list.append(
                    Snapshot(
                        id=f'{night:02d}{kind[0]}{minute}'.ljust(64, '0'),
                        time=when + dt.timedelta(minutes=minute),
                        tags=('op', f'run:{run}', kind),
                        paths=('/scratch/jobs/0b2c0000-0000-4000-8000-000000000000/manifest',)
                        if minute == 8
                        else (),
                        hostname='openprocessor',
                    )
                )
        self.unlocked = 0

    def kept_runs(self) -> set[uuid.UUID]:
        newest = sorted(self.runs.items(), key=lambda item: item[1], reverse=True)
        return {run for run, _when in newest[:KEEP_DAILY]}

    def snapshots(self, *, timeout_s: float, tags: Sequence[str] = ()) -> list[Snapshot]:
        return list(self.snapshots_list)

    def unlock(self, *, timeout_s: float) -> None:
        self.unlocked += 1

    def forget(self, policy: Any, *, timeout_s: float) -> Any:
        assert policy.keep_daily == KEEP_DAILY
        kept = self.kept_runs()
        gone = [s.id for s in self.snapshots_list if 'db' in s.tags and _run_of(s) not in kept]
        self.forget_snapshots(gone, timeout_s=timeout_s)
        return SimpleNamespace(removed=tuple(gone), kept_count=len(kept))

    def forget_snapshots(self, snapshots: Sequence[str], *, timeout_s: float) -> None:
        self.snapshots_list = [s for s in self.snapshots_list if s.id not in snapshots]

    def prune(self, *, timeout_s: float) -> None:
        pass


def _run_of(snapshot: Snapshot) -> uuid.UUID:
    return uuid.UUID(next(t for t in snapshot.tags if t.startswith('run:')).removeprefix('run:'))


@pytest.fixture
def conn(pg_env: PgDatabase) -> Iterator[Any]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as connection:
        yield connection


async def test_a_prune_over_forty_nights_keeps_the_points_the_policy_keeps_and_the_index_matches_the_repository(
    bound_async_engine: AsyncEngine, conn: Any
) -> None:
    key = int(
        conn.execute(
            'INSERT INTO backup_targets (name, kind, repository, keep_daily, keep_weekly, keep_monthly) '
            "VALUES (%s, 'local', '/b/r', %s, 0, 0) RETURNING target_key",
            (f'bk-{uuid.uuid4().hex[:8]}', KEEP_DAILY),
        ).fetchone()[0]
    )
    repository = Repository()
    first = await reconcile.reconcile(repository, key)
    assert first.added == DAYS

    target = SimpleNamespace(target_key=key, keep_daily=KEEP_DAILY, keep_weekly=0, keep_monthly=0)
    result = await retention.prune(as_target_row(target), repository)

    assert repository.unlocked == 1
    assert result.forgotten_rows == DAYS - KEEP_DAILY
    listed = {
        r[0]
        for r in conn.execute(
            "SELECT run_id FROM backup_runs WHERE target_key = %s AND kind = 'backup' "
            "AND status = 'succeeded' AND db_snapshot IS NOT NULL AND forgotten_at IS NULL",
            (key,),
        ).fetchall()
    }
    assert listed == repository.kept_runs()
    indexed = {
        r[0]
        for r in conn.execute(
            'SELECT db_snapshot FROM backup_runs WHERE target_key = %s AND forgotten_at IS NULL',
            (key,),
        ).fetchall()
    }
    in_repository = {s.id for s in repository.snapshots_list if 'db' in s.tags}
    assert {i for i in indexed if any(r.startswith(i) for r in in_repository)} == indexed
    assert len(indexed) == len(in_repository)
