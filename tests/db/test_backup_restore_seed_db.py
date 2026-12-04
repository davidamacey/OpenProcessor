"""What the restore prepare writes into the restore database, on a real PostgreSQL (chapter 11 gate, run 3).

C11-6: the backup's own target rows keep their settings (a fresh install's default row must not turn
``include_originals`` back off); C11-7: the restore's own job row is committed, so ``GET /jobs/<id>`` finds it after
the swap.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from typing import TYPE_CHECKING

import pytest
from backup.test_restore_prepare import POINT, TARGET
from fixtures.job_rows import deployment_session, new_job, sql

from src.db.repos import jobs as jobs_repo
from src.services.backup import restore, swap


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

STAMP = '20261201030000'


def _request(
    pg: PgDatabase, *, live_name: str, live_id: uuid.UUID, job: object
) -> restore.PrepareRequest:
    live = dataclasses.replace(TARGET, name=live_name, target_id=live_id, include_originals=False)
    return restore.PrepareRequest(
        run_id=uuid.uuid4(),
        target=live,
        point=POINT,
        live=pg.settings.name,
        stamp=STAMP,
        live_targets=(restore.target_document(live),),
        job=job,  # type: ignore[arg-type]
    )


def _seeded(pg: PgDatabase, monkeypatch: pytest.MonkeyPatch) -> tuple[restore.PrepareRequest, str]:
    """The restore database holds the backup's row (originals on); the live install's default row says off."""
    name = f'bk-{uuid.uuid4().hex[:8]}'
    sql(
        pg,
        'INSERT INTO backup_targets (name, kind, repository, include_originals) '
        "VALUES (%s, 'local', '/backup/local/repository', true)",
        name,
    )
    with deployment_session(pg.engine('app')) as session:
        queued = jobs_repo.insert_queued(
            session,
            new_job(
                None,
                'backup_restore',
                queue='backup',
                exclusive_group='backup',
                params={},
                max_queue_wait=dt.timedelta(hours=2),
            ),
        ).job
    with deployment_session(pg.engine('app')) as session:
        row = jobs_repo.get(session, queued.id)
    # the restored database never held the live database's job row
    sql(pg, 'DELETE FROM jobs WHERE id = %s', queued.id)
    monkeypatch.setattr(swap, 'super_engine', lambda *_a, **_k: pg.engine('super'))
    return _request(pg, live_name=name, live_id=uuid.uuid4(), job=row), name


def test_the_backups_target_settings_win_over_the_live_default_row(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, name = _seeded(pg, monkeypatch)
    deps = restore.LiveDeps(pg.settings, request.target, None)  # type: ignore[arg-type]
    deps.seed(request)
    [(originals, target_id)] = sql(
        pg, 'SELECT include_originals, target_id FROM backup_targets WHERE name = %s', name
    )
    assert originals is True
    assert target_id == request.target.target_id  # the wire id stays the live install's


def test_the_restores_own_job_row_is_committed_into_the_restore_database(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _name = _seeded(pg, monkeypatch)
    assert request.job is not None
    deps = restore.LiveDeps(pg.settings, request.target, None)  # type: ignore[arg-type]
    deps.seed(request)
    assert sql(pg, 'SELECT status FROM jobs WHERE id = %s', request.job.id) == [('completed',)]
