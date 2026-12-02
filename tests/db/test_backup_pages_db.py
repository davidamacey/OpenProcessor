"""A target's runs and restore points, and the run-now route's job, on a real PostgreSQL (pending the wave run)."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.services.backup import targets
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.jobs import service as jobs_service


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest.fixture
def conn(pg_env: PgDatabase) -> Iterator[Any]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as connection:
        yield connection


@pytest.fixture
def target(conn: Any) -> tuple[int, str]:
    made = conn.execute(
        'INSERT INTO backup_targets (name, kind, repository, time_zone) '
        "VALUES (%s, 'local', '/b/r', 'Europe/Lisbon') RETURNING target_key, target_id",
        (f'bk-{uuid.uuid4().hex[:8]}',),
    ).fetchone()
    return made[0], str(made[1])


def _run(conn: Any, key: int, minute: int, **columns: Any) -> uuid.UUID:
    values = {
        'run_id': uuid.uuid4(),
        'target_key': key,
        'kind': 'backup',
        'status': 'succeeded',
        'started_at': f'2026-11-{minute // 60 + 1:02d}T03:{minute % 60:02d}:00Z',
        'finished_at': f'2026-11-{minute // 60 + 1:02d}T03:{minute % 60:02d}:30Z',
        **columns,
    }
    if isinstance(values.get('manifest'), dict):
        values['manifest'] = json.dumps(values['manifest'])
    conn.execute(
        f'INSERT INTO backup_runs ({", ".join(values)}) '  # nosec B608
        f'VALUES ({", ".join(["%s"] * len(values))})',
        tuple(values.values()),
    )
    return values['run_id']


async def test_runs_come_newest_first_by_cursor_with_a_capped_total(
    bound_async_engine: AsyncEngine, conn: Any, target: tuple[int, str]
) -> None:
    key, wire = target
    for minute in range(5):
        _run(conn, key, minute)
    _run(conn, key, 5, status='failed', error_code='dump_failed')
    _run(conn, key, 6, kind='verify')
    async with async_session_factory()() as session:
        first = await targets.list_runs(session, wire, None, 3)
        second = await targets.list_runs(session, wire, first.next_cursor, 3)
        last = await targets.list_runs(session, wire, second.next_cursor, 3)
    assert [r.kind for r in first.runs] == ['verify', 'backup', 'backup']
    assert first.runs[1].error_code == 'dump_failed'
    assert first.total == 7
    assert len(second.runs) == 3
    assert len(last.runs) == 1
    assert last.next_cursor is None
    seen = [r.run_id for p in (first, second, last) for r in p.runs]
    assert len(set(seen)) == 7


async def test_restore_points_are_the_good_unforgotten_backups_with_their_phrase(
    bound_async_engine: AsyncEngine, conn: Any, target: tuple[int, str]
) -> None:
    key, wire = target
    manifest = {
        'row_counts': {'photos': 100, 'claims': 10},
        'bytes_total': 10_000,
        'promoted_models': [],
    }
    good = _run(conn, key, 1, manifest=manifest)
    _run(conn, key, 2, forgotten_at='2026-11-20T00:00:00Z', manifest=manifest)
    _run(conn, key, 3, status='failed')
    partial = _run(
        conn,
        key,
        4,
        status='partial',
        manifest={**manifest, 'unreadable': ['/s/originals/aa/erased.jpg']},
    )
    _run(conn, key, 5, kind='verify')
    async with async_session_factory()() as session:
        page = await targets.list_restore_points(session, wire, None, 10)
    assert [p.run_id for p in page.points] == [str(partial), str(good)]
    assert page.total == 2
    newest, point = page.points
    assert 'erased.jpg' in newest.note
    assert point.note == ''
    assert point.confirm_phrase == 'Sunday 1 November 2026, 03:01'
    assert point.size_bytes == 10_000


async def test_the_estimate_comes_from_the_last_restore_and_scales_with_size(
    bound_async_engine: AsyncEngine, conn: Any, target: tuple[int, str]
) -> None:
    key, wire = target
    manifest = {'row_counts': {'photos': 1, 'claims': 1}, 'bytes_total': 20_000_000_000}
    _run(conn, key, 1, manifest=manifest)
    _run(
        conn,
        key,
        2,
        kind='restore',
        started_at='2026-11-01T05:00:00Z',
        finished_at='2026-11-01T05:10:00Z',
        detail=json.dumps({'size_bytes': 10_000_000_000}),
    )
    async with async_session_factory()() as session:
        page = await targets.list_restore_points(session, wire, None, 10)
    assert page.points[0].estimate_minutes == 20


async def test_an_unknown_target_is_a_404_and_a_foreign_cursor_a_cursor_error(
    bound_async_engine: AsyncEngine, target: tuple[int, str]
) -> None:
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as raised:
            await targets.list_runs(session, str(uuid.uuid4()), None, 10)
        assert raised.value.status_code == 404
        with pytest.raises(CursorError):
            await targets.list_runs(session, target[1], encode_cursor('other', [1]), 10)


async def test_run_now_queues_one_backup_job_and_a_second_press_answers_that_job(
    bound_async_engine: AsyncEngine,
    conn: Any,
    target: tuple[int, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(
        jobs_service.dispatching, 'dispatch', lambda kind, job_id: sent.append(kind)
    )
    monkeypatch.setattr(jobs_service, 'wake', lambda _project: None)
    async with async_session_factory()() as session:
        first = await targets.start_run(session, target[1])
    async with async_session_factory()() as session:
        again = await targets.start_run(session, target[1])
    assert first.kind == 'backup_run'
    assert again.id == first.id
    assert sent == ['backup_run']
    queue, status, params = conn.execute(
        'SELECT queue, status, params FROM jobs WHERE id = %s', (uuid.UUID(first.id),)
    ).fetchone()
    assert (queue, status) == ('backup', 'queued')
    assert params == {'target_id': target[1]}
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as raised:
            await targets.start_run(session, str(uuid.uuid4()))
    assert raised.value.status_code == 404
