"""The reconcile against a real PostgreSQL (pending the wave run): the upsert by snapshot, the forgotten marking,
and that a row that exists keeps its status."""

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


def _run_snapshots(run: uuid.UUID, tag: str, minute: int = 0) -> list[Snapshot]:
    def snap(kind: str, at: int) -> Snapshot:
        return Snapshot(
            id=(tag + kind) * 8 + '0' * 40,
            time=T0 + dt.timedelta(minutes=minute + at),
            tags=('op', f'run:{run}', kind),
            paths=('/scratch/jobs/0b2c0000-0000-4000-8000-000000000000/manifest',)
            if at == 8
            else (),
            hostname='openprocessor',
        )

    return [snap('files', 0), snap('db', 5), snap('files', 8)]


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


def _rows(conn: Any, key: int) -> dict[uuid.UUID, tuple[Any, ...]]:
    found = conn.execute(
        'SELECT run_id, status, db_snapshot, files_snapshots, forgotten_at IS NOT NULL '
        'FROM backup_runs WHERE target_key = %s',
        (key,),
    ).fetchall()
    return {r[0]: r[1:] for r in found}


async def test_a_run_the_index_lacks_is_added_once_as_a_good_restore_point(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    run = uuid.uuid4()
    repository = Repository(_run_snapshots(run, 'a'))
    first = await reconcile.reconcile(repository, target)
    second = await reconcile.reconcile(repository, target)
    assert (first.added, second.added) == (1, 0)
    status, db_snapshot, files, forgotten = _rows(conn, target)[run]
    assert status == 'succeeded'
    assert db_snapshot.startswith('ad')
    assert len(files) == 2
    assert forgotten is False


async def test_a_row_that_exists_keeps_its_status_and_a_failed_runs_snapshots_are_no_point(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    failed = uuid.uuid4()
    short = ('bd' * 8)[:8]
    conn.execute(
        'INSERT INTO backup_runs (run_id, target_key, kind, status, error_code, db_snapshot) '
        "VALUES (%s, %s, 'backup', 'failed', 'source_unreadable', %s)",
        (failed, target, short),
    )
    result = await reconcile.reconcile(Repository(_run_snapshots(failed, 'b')), target)
    assert result.added == 0
    assert _rows(conn, target)[failed][0] == 'failed'


async def test_a_run_adopted_from_a_stopped_worker_is_partial_and_stays_a_point(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    run = uuid.uuid4()
    conn.execute(
        "INSERT INTO backup_runs (run_id, target_key, kind, status) VALUES (%s, %s, 'backup', 'running')",
        (run, target),
    )
    result = await reconcile.reconcile(Repository(_run_snapshots(run, 'c')), target)
    assert result.added == 1
    assert _rows(conn, target)[run][0] == 'partial'
    code = conn.execute('SELECT error_code FROM backup_runs WHERE run_id = %s', (run,)).fetchone()[
        0
    ]
    assert code == 'backup_interrupted'


async def test_a_failed_run_the_index_lacks_is_not_added(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    run = uuid.uuid4()
    snapshots = _run_snapshots(run, 'e')
    marker = Snapshot(
        id='f' * 64,
        time=T0 + dt.timedelta(minutes=9),
        tags=('op', f'run:{run}', 'failed'),
        paths=(),
        hostname='openprocessor',
    )
    result = await reconcile.reconcile(Repository([*snapshots, marker]), target)
    assert result.added == 0
    assert run not in _rows(conn, target)


async def test_a_run_whose_dump_is_gone_is_marked_forgotten_and_one_that_is_there_is_not(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    kept, gone = uuid.uuid4(), uuid.uuid4()
    kept_snapshots = _run_snapshots(kept, 'c')
    short = kept_snapshots[1].id[:8]
    for run, snapshot in ((kept, short), (gone, 'deadbeef')):
        conn.execute(
            'INSERT INTO backup_runs (run_id, target_key, kind, status, db_snapshot) '
            "VALUES (%s, %s, 'backup', 'succeeded', %s)",
            (run, target, snapshot),
        )
    result = await reconcile.reconcile(Repository(kept_snapshots), target)
    rows = _rows(conn, target)
    assert result.forgotten == 1
    assert rows[kept][-1] is False
    assert rows[gone][-1] is True


async def test_an_empty_repository_forgets_every_run_of_the_target_and_no_other_targets(
    bound_async_engine: AsyncEngine, conn: Any, target: int
) -> None:
    other = int(
        conn.execute(
            "INSERT INTO backup_targets (name, kind, repository) VALUES (%s, 'local', '/b/o') "
            'RETURNING target_key',
            (f'bk-{uuid.uuid4().hex[:8]}',),
        ).fetchone()[0]
    )
    mine, theirs = uuid.uuid4(), uuid.uuid4()
    for run, key in ((mine, target), (theirs, other)):
        conn.execute(
            'INSERT INTO backup_runs (run_id, target_key, kind, status, db_snapshot) '
            "VALUES (%s, %s, 'backup', 'succeeded', 'cafef00d')",
            (run, key),
        )
    await reconcile.reconcile(Repository([]), target)
    assert _rows(conn, target)[mine][-1] is True
    assert _rows(conn, other)[theirs][-1] is False
