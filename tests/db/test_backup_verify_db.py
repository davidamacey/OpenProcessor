"""The statements of a verify on a real PostgreSQL (pending the wave run): the rows it writes, the rule that only a
passed restore test makes a run good, and the rotating check group.

The application role writes these deployment-wide rows through ``deployment_tx``. The decisions that make the
result are in ``tests/backup/test_verify.py`` (no database).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.db.repos import backup_runs as runs_repo
from src.db.session import async_session_factory, deployment_tx


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = [pytest.mark.db, pytest.mark.asyncio]

PASSED = {'passed': True, 'message': 'ok', 'tables_checked': 3}
FAILED = {'passed': False, 'error_code': 'verify_mismatch', 'message': 'no'}
CHECKED = {'passed': True, 'read_subset': '2/28', 'message': 'part'}


@pytest.fixture
def conn(pg_env: PgDatabase):
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as connection:
        yield connection


def _target(conn: Any, groups: int = 3, next_group: int = 1) -> int:
    return conn.execute(
        'INSERT INTO backup_targets (name, kind, repository, check_groups, check_next_group) '
        "VALUES (%s, 'local', '/b/r', %s, %s) RETURNING target_key",
        (f'vf-{uuid.uuid4().hex[:8]}', groups, next_group),
    ).fetchone()[0]


def _backup_run(conn: Any, key: int) -> uuid.UUID:
    run_id = uuid.uuid4()
    conn.execute(
        'INSERT INTO backup_runs (run_id, target_key, kind, status, db_snapshot) '
        "VALUES (%s, %s, 'backup', 'succeeded', %s)",
        (run_id, key, uuid.uuid4().hex[:8]),
    )
    return run_id


def _row(conn: Any, run_id: uuid.UUID) -> tuple[Any, ...]:
    return conn.execute(
        'SELECT verified_at IS NOT NULL, verify FROM backup_runs WHERE run_id = %s', (run_id,)
    ).fetchone()


async def test_a_passed_restore_test_makes_the_run_good_and_a_later_failure_takes_it_back(
    bound_async_engine: AsyncEngine, conn: Any
) -> None:
    key = _target(conn)
    run_id = _backup_run(conn, key)
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await runs_repo.record_restore_test(session, run_id, PASSED, passed=True)
    assert _row(conn, run_id) == (True, PASSED)
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await runs_repo.record_restore_test(session, run_id, FAILED, passed=False)
    assert _row(conn, run_id) == (False, FAILED)


async def test_a_repository_check_never_makes_a_run_good_nor_overwrites_a_restore_test(
    bound_async_engine: AsyncEngine, conn: Any
) -> None:
    key = _target(conn)
    fresh, tested = _backup_run(conn, key), _backup_run(conn, key)
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await runs_repo.record_restore_test(session, tested, PASSED, passed=True)
        await runs_repo.record_check(session, fresh, CHECKED)
        await runs_repo.record_check(session, tested, CHECKED)
    assert _row(conn, fresh) == (False, CHECKED)
    assert _row(conn, tested) == (True, PASSED)


async def test_a_verify_row_is_written_running_then_finished_and_a_stale_one_is_failed(
    bound_async_engine: AsyncEngine, conn: Any
) -> None:
    key = _target(conn)
    stale, fresh = uuid.uuid4(), uuid.uuid4()
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await runs_repo.insert_verify_running(session, stale, key, None)
        assert await runs_repo.fail_stale_verifies(session, key) == 1
        await runs_repo.insert_verify_running(session, fresh, key, None)
        await runs_repo.finish_verify(
            session, fresh, status='failed', error_code='verify_mismatch', verify=FAILED
        )
        assert await runs_repo.fail_stale_verifies(session, key) == 0
    rows = conn.execute(
        'SELECT kind, status, error_code, verify, finished_at IS NOT NULL FROM backup_runs '
        'WHERE target_key = %s ORDER BY run_key',
        (key,),
    ).fetchall()
    assert rows == [
        ('verify', 'failed', None, None, True),
        ('verify', 'failed', 'verify_mismatch', FAILED, True),
    ]


async def test_a_run_is_found_by_its_wire_id_only_inside_its_own_target(
    bound_async_engine: AsyncEngine, conn: Any
) -> None:
    mine, other = _target(conn), _target(conn)
    run_id = _backup_run(conn, mine)
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        found = await runs_repo.run_by_id(session, mine, run_id)
        assert found is not None
        assert found.run_id == run_id
        assert await runs_repo.run_by_id(session, other, run_id) is None
        assert await runs_repo.run_by_id(session, mine, uuid.uuid4()) is None


async def test_the_check_group_walks_one_two_three_and_starts_again(
    bound_async_engine: AsyncEngine, conn: Any
) -> None:
    key = _target(conn, groups=3, next_group=2)
    seen = []
    for _ in range(3):
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            await runs_repo.advance_check_group(session, key)
        seen.append(
            conn.execute(
                'SELECT check_next_group FROM backup_targets WHERE target_key = %s', (key,)
            ).fetchone()[0]
        )
    assert seen == [3, 1, 2]
