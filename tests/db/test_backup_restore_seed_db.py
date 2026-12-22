"""What the restore prepare writes into the restore database, on a real PostgreSQL (chapter 11 gate, run 3).

C11-6: the backup's own target rows keep their settings (a fresh install's default row must not turn
``include_originals`` back off); C11-7: the restore's own job row is committed, so ``GET /jobs/<id>`` finds it after
the swap; C11-7b (run 4): the undo's own job row the same, into the kept database it swaps back; C11-7b (run 5): the
copy belongs to the person who started the job (``GET /curation/jobs/<id>`` shows a deployment job to that person
only, ``services/jobs/status.get_job``), found by their public id, else to the owner of that database.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _accounts_rows import owner_key, person
from backup.test_restore_prepare import POINT, TARGET
from fixtures.job_rows import deployment_session, new_job, sql

from src.db.repos import jobs as jobs_repo, jobs_listing
from src.services.backup import finish, restore, swap


if TYPE_CHECKING:
    from pathlib import Path

    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

STAMP = '20261201030000'


def _request(
    pg: PgDatabase, *, live_name: str, live_id: uuid.UUID, job: jobs_repo.CarriedJob
) -> restore.PrepareRequest:
    live = dataclasses.replace(TARGET, name=live_name, target_id=live_id, include_originals=False)
    return restore.PrepareRequest(
        run_id=uuid.uuid4(),
        target=live,
        point=POINT,
        live=pg.settings.name,
        stamp=STAMP,
        live_targets=(restore.target_document(live),),
        job=job,
    )


def _job_row_elsewhere(pg: PgDatabase, kind: str, *, by: int | None = None) -> jobs_repo.CarriedJob:
    """A job row of the live database, which the database the swap brings in never held, started by ``by``."""
    with deployment_session(pg.engine('app')) as session:
        queued = jobs_repo.insert_queued(
            session,
            new_job(
                None,
                kind,
                queue='backup',
                exclusive_group='backup',
                params={},
                max_queue_wait=dt.timedelta(hours=2),
            ),
        ).job
    sql(pg, 'UPDATE jobs SET requested_by_user_key = %s WHERE id = %s', by, queued.id)
    with deployment_session(pg.engine('app')) as session:
        carried = jobs_repo.get_carried(session, queued.id)
    assert carried is not None
    sql(pg, 'DELETE FROM jobs WHERE id = %s', queued.id)
    return carried


def _shown_to(pg: PgDatabase, job_id: uuid.UUID) -> int | None:
    """The person ``GET /curation/jobs/<id>`` shows the job to: ``status.get_job`` compares this key."""
    with deployment_session(pg.engine('app')) as session:
        found = jobs_listing.get_one(session, jobs_listing.JobFilter(None), job_id)
    assert found is not None
    return found.row.requested_by_user_key


def _paused_job(pg: PgDatabase, group: str, *, asked_at: dt.datetime) -> uuid.UUID:
    with deployment_session(pg.engine('app')) as session:
        job = jobs_repo.insert_queued(
            session,
            new_job(
                None,
                'backup_restore',
                queue='backup',
                exclusive_group=group,
                params={},
                max_queue_wait=dt.timedelta(hours=2),
            ),
        ).job
    sql(
        pg,
        "UPDATE jobs SET status = 'paused', pause_reason = 'user', pause_requested_at = %s WHERE id = %s",
        asked_at,
        job.id,
    )
    return job.id


def _a_person(pg: PgDatabase) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return person(conn, role='admin')


def _seeded(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch, *, by: int | None = None
) -> tuple[restore.PrepareRequest, str]:
    """The restore database holds the backup's row (originals on); the live install's default row says off."""
    name = f'bk-{uuid.uuid4().hex[:8]}'
    sql(
        pg,
        'INSERT INTO backup_targets (name, kind, repository, include_originals) '
        "VALUES (%s, 'local', '/backup/local/repository', true)",
        name,
    )
    row = _job_row_elsewhere(pg, 'backup_restore', by=by)
    monkeypatch.setattr(swap, 'super_engine', lambda *_a, **_k: pg.engine('super'))
    return _request(pg, live_name=name, live_id=uuid.uuid4(), job=row), name


def test_the_backups_target_settings_win_over_the_live_default_row(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    request, name = _seeded(pg, monkeypatch)
    deps = restore.LiveDeps(pg.settings, request.target, tmp_path)
    deps.seed(request)
    [(originals, target_id)] = sql(
        pg, 'SELECT include_originals, target_id FROM backup_targets WHERE name = %s', name
    )
    assert originals is True
    assert target_id == request.target.target_id  # the wire id stays the live install's


def test_the_restores_own_job_row_is_committed_into_the_restore_database(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started_by = _a_person(pg)
    request, _name = _seeded(pg, monkeypatch, by=started_by)
    assert request.job is not None
    deps = restore.LiveDeps(pg.settings, request.target, tmp_path)
    deps.seed(request)
    job_id = request.job.row.id
    assert sql(pg, 'SELECT status FROM jobs WHERE id = %s', job_id) == [('completed',)]
    assert _shown_to(pg, job_id) == started_by


def test_a_job_whose_person_the_other_database_lacks_is_shown_to_its_owner(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    request, _name = _seeded(pg, monkeypatch, by=_a_person(pg))
    assert request.job is not None
    stranger = dataclasses.replace(request.job, person_id=uuid.uuid4())
    deps = restore.LiveDeps(pg.settings, request.target, tmp_path)
    deps.seed(dataclasses.replace(request, job=stranger))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        owner = owner_key(conn)
    assert _shown_to(pg, stranger.row.id) == owner


def test_the_undos_own_job_row_is_committed_into_the_kept_database(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finish job's row lives in the restored database, which the undo sets aside and drops; the kept database
    it swaps back gets the row as finished, in the transaction that writes the undo's run row."""
    name = f'bk-{uuid.uuid4().hex[:8]}'
    sql(
        pg,
        "INSERT INTO backup_targets (name, kind, repository) VALUES (%s, 'local', '/backup/local/repository')",
        name,
    )
    [(target_id,)] = sql(pg, 'SELECT target_id FROM backup_targets WHERE name = %s', name)
    started_by = _a_person(pg)
    carried = _job_row_elsewhere(pg, finish.JOB_KIND, by=started_by)
    # the kept database holds the jobs the restore's drain paused, and one a person had paused before it
    restored_at = swap.started_at(STAMP)
    drained = _paused_job(pg, 'drained', asked_at=restored_at + dt.timedelta(seconds=30))
    theirs = _paused_job(pg, 'theirs', asked_at=restored_at - dt.timedelta(hours=1))
    monkeypatch.setattr(swap, 'super_engine', lambda *_a, **_k: pg.engine('super'))
    request = finish.UndoRequest(
        run_id=carried.row.id,
        kept=finish.Kept(name=pg.settings.name, target_id=target_id, restored_at=restored_at),
        live=pg.settings.name,
        stamp=STAMP,
        live_targets=(),
        job=carried,
    )
    finish._LiveDeps(pg.settings).seed_undo(request)
    assert sql(pg, 'SELECT status, result FROM jobs WHERE id = %s', carried.row.id) == [
        ('completed', finish.undo_result(request))
    ]
    assert _shown_to(pg, carried.row.id) == started_by
    assert sql(pg, 'SELECT status, pause_reason FROM jobs WHERE id = %s', drained) == [
        ('queued', None)
    ]
    assert sql(pg, 'SELECT status, pause_reason FROM jobs WHERE id = %s', theirs) == [
        ('paused', 'user')
    ]
    assert sql(pg, 'SELECT kind FROM backup_runs WHERE run_id = %s', request.run_id) == [
        (swap.UNDO_KIND,)
    ]
