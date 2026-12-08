"""The backup targets service on a real PostgreSQL (pending the wave run): the overview, the patch and its refusals.

The application role reads and writes the deployment-wide tables with no project bound; every statement here runs
through ``deployment_tx`` as that role.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.schemas.curation.backup import BackupTargetPatch, MaintenanceState
from src.services.backup import targets


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncEngine

pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest.fixture
def target(pg_env: PgDatabase) -> tuple[int, str]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        made = conn.execute(
            'INSERT INTO backup_targets (name, kind, repository) '
            "VALUES (%s, 'local', '/backup/local/repository') RETURNING target_key, target_id",
            (f'bk-{uuid.uuid4().hex[:8]}',),
        ).fetchone()
    assert made is not None
    return made[0], str(made[1])


def _run(pg: PgDatabase, target_key: int, **columns: Any) -> None:
    values = {'run_id': uuid.uuid4(), 'target_key': target_key, 'kind': 'backup', **columns}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            f'INSERT INTO backup_runs ({", ".join(values)}) '  # nosec B608
            f'VALUES ({", ".join(["%s"] * len(values))})',
            tuple(values.values()),
        )


async def test_a_target_that_never_ran_is_served_with_its_defaults(
    bound_async_engine: AsyncEngine, target: tuple[int, str]
) -> None:
    async with async_session_factory()() as session:
        served = await targets.overview(session, MaintenanceState())
    mine = next(t for t in served.targets if t.target_id == target[1])
    assert mine.state == 'never_run'
    assert mine.schedule.schedule_hour == 3
    assert mine.last_run is None
    assert served.kept_database is None
    assert served.time_zones
    assert served.add_target_command == targets.ADD_TARGET_COMMAND


async def test_the_overview_reads_each_targets_newest_run_and_restore_point(
    pg_env: PgDatabase, bound_async_engine: AsyncEngine, target: tuple[int, str]
) -> None:
    _run(
        pg_env, target[0], status='succeeded', db_snapshot='old', finished_at='2026-11-01T03:10:00Z'
    )
    _run(pg_env, target[0], status='failed', error_code='dump_failed')
    async with async_session_factory()() as session:
        served = await targets.overview(session, MaintenanceState())
    mine = next(t for t in served.targets if t.target_id == target[1])
    assert mine.state == 'failing'
    assert mine.last_run is not None
    assert mine.last_run.error_code == 'dump_failed'
    assert mine.last_success_at == '2026-11-01T03:10:00Z'


async def test_a_patch_changes_only_the_fields_sent_and_answers_the_target(
    bound_async_engine: AsyncEngine, target: tuple[int, str]
) -> None:
    body = BackupTargetPatch.model_validate(
        {'schedule_hour': 5, 'time_zone': 'Europe/Lisbon', 'keep_daily': 30, 'enabled': False}
    )
    async with async_session_factory()() as session:
        changed = await targets.patch_target(session, target[1], body)
    assert (changed.schedule.schedule_hour, changed.schedule.time_zone) == (5, 'Europe/Lisbon')
    assert changed.retention.keep_daily == 30
    assert changed.retention.keep_weekly == 8  # untouched
    assert changed.enabled is False


async def test_a_patch_of_an_unknown_target_is_a_404(bound_async_engine: AsyncEngine) -> None:
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as raised:
            await targets.patch_target(session, str(uuid.uuid4()), BackupTargetPatch())
    assert raised.value.status_code == 404


async def test_a_patch_naming_a_source_that_does_not_exist_is_refused_and_changes_nothing(
    bound_async_engine: AsyncEngine, target: tuple[int, str]
) -> None:
    body = BackupTargetPatch.model_validate(
        {'include_sources': [str(uuid.uuid4())], 'keep_daily': 2}
    )
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as raised:
            await targets.patch_target(session, target[1], body)
        assert raised.value.status_code == 422
    async with async_session_factory()() as session:
        served = await targets.overview(session, MaintenanceState())
    assert next(t for t in served.targets if t.target_id == target[1]).retention.keep_daily == 14


async def test_a_retention_that_keeps_nothing_is_refused_by_the_service_before_the_database(
    bound_async_engine: AsyncEngine, target: tuple[int, str]
) -> None:
    body = BackupTargetPatch.model_validate({'keep_daily': 0, 'keep_weekly': 0, 'keep_monthly': 0})
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as raised:
            await targets.patch_target(session, target[1], body)
    assert raised.value.status_code == 422
