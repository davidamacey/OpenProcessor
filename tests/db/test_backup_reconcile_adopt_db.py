"""A run the repository holds completely while its row still says ``running`` is a restore point (chapter 11 gate,
C11-5).

Its worker stopped, or the database dropped, between the last file pass and the row's end: the row has no snapshot
and no manifest, while the repository holds the run's ``db`` and ``files`` snapshots under its ``run:<id>`` tag. The
reconcile adopts such a row (matched by the run's tag, which is the row's ``run_id``) and closes it, so
``backup_runs`` equals the repository's snapshots and the library offers the point.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.clients.restic import Snapshot
from src.services.backup import reconcile


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = [pytest.mark.db, pytest.mark.asyncio]

T0 = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.UTC)


class Repository:
    def __init__(self, snapshots: list[Snapshot]) -> None:
        self.snapshots_list = snapshots

    def snapshots(self, *, timeout_s: float, tags: Sequence[str] = ()) -> list[Snapshot]:
        return self.snapshots_list


def _snapshots(run: uuid.UUID, tag: str, *, dump: bool = True) -> list[Snapshot]:
    def snap(kind: str, at: int) -> Snapshot:
        return Snapshot(
            id=(tag + kind) * 8 + '0' * 40,
            time=T0 + dt.timedelta(minutes=at),
            tags=('op', f'run:{run}', kind),
            # the last file pass is known by its job's manifest folder
            paths=('/scratch/jobs/0b2c0000-0000-4000-8000-000000000000/manifest',)
            if at == 8
            else (),
            hostname='openprocessor',
        )

    return [snap('files', 0), *([snap('db', 5)] if dump else []), snap('files', 8)]


@pytest.fixture
def conn(pg_env: PgDatabase) -> Iterator[Any]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as connection:
        yield connection


@pytest.fixture
def target(conn: Any) -> int:
    return int(
        conn.execute(
            "INSERT INTO backup_targets (name, kind, repository) VALUES (%s, 'local', '/b/r') "
            'RETURNING target_key',
            (f'bk-{uuid.uuid4().hex[:8]}',),
        ).fetchone()[0]
    )


def _running(conn: Any, target: int, run: uuid.UUID, kind: str = 'backup') -> None:
    conn.execute(
        'INSERT INTO backup_runs (run_id, target_key, kind, status) VALUES (%s, %s, %s, %s)',
        (run, target, kind, 'running'),
    )


def _row(conn: Any, run: uuid.UUID) -> tuple[Any, ...]:
    return conn.execute(
        'SELECT status, db_snapshot, files_snapshots, finished_at IS NOT NULL, forgotten_at IS NOT NULL '
        'FROM backup_runs WHERE run_id = %s',
        (run,),
    ).fetchone()


async def test_the_run_the_dump_was_taken_in_is_adopted_and_closed_as_a_restore_point(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    run = uuid.uuid4()
    _running(conn, target, run)
    repository = Repository(_snapshots(run, 'a'))
    first = await reconcile.reconcile(repository, target)
    second = await reconcile.reconcile(repository, target)
    status, db_snapshot, files, finished, forgotten = _row(conn, run)
    # partial, not succeeded: the check of unreadable files never ran
    assert (status, finished, forgotten) == ('partial', True, False)
    assert conn.execute(
        'SELECT error_code FROM backup_runs WHERE run_id = %s', (run,)
    ).fetchone() == ('backup_interrupted',)
    assert db_snapshot.startswith('ad')
    assert len(files) == 2
    assert (first.added, second.added) == (1, 0)
    listed = conn.execute(
        "SELECT count(*) FROM backup_runs WHERE target_key = %s AND status = 'partial' "
        'AND db_snapshot IS NOT NULL AND forgotten_at IS NULL',
        (target,),
    ).fetchone()[0]
    assert listed == 1


async def test_a_running_row_the_repository_holds_no_complete_run_for_stays_running(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    run = uuid.uuid4()
    _running(conn, target, run)
    await reconcile.reconcile(Repository(_snapshots(run, 'b', dump=False)), target)
    assert _row(conn, run)[:2] == ('running', None)


async def test_only_a_backup_row_is_adopted_not_the_restore_or_a_failed_run(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    restore, failed = uuid.uuid4(), uuid.uuid4()
    _running(conn, target, restore, kind='restore')
    conn.execute(
        'INSERT INTO backup_runs (run_id, target_key, kind, status, error_code) '
        "VALUES (%s, %s, 'backup', 'failed', 'source_unreadable')",
        (failed, target),
    )
    await reconcile.reconcile(
        Repository([*_snapshots(restore, 'c'), *_snapshots(failed, 'd')]), target
    )
    assert _row(conn, restore)[:2] == ('running', None)
    assert _row(conn, failed)[0] == 'failed'
