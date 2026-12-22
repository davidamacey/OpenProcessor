"""Step 6 of the restore: the post-restore transaction.

Offline: a recording session checks the order and the parameters of the statements. Against PostgreSQL (``-m db``,
pending the wave run): restored ``added_xid`` above the counter are settled and a rule cursor meets them, restored
``running`` jobs are ``interrupted`` and a late fenced write of such a job changes nothing, ``events`` is empty, the
restore row is closed with the kept database.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from sqlalchemy.orm import Session

from src.db.repos import (
    automation_runs,
    backup_runs as runs_repo,
    gpu_arbiter,
    jobs_reaper,
    phone_sync,
)
from src.services.backup import post_restore
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.postgres import PgDatabase

RUN_ID = uuid.UUID('5d0f3c1a-7e2b-4a69-9c84-1b6e2d7f0a35')
KEPT = post_restore.KeptFacts(
    name='openprocessor_before_20261201030000',
    size_bytes=7_000_000,
    created_at='2026-12-01T03:05:00+00:00',
    restored_size_bytes=6_000_000,
)


class _Result:
    def __init__(self, *, scalar: Any = None, rows: list[Any] | None = None, rowcount: int = 0):
        self._scalar = scalar
        self._rows = rows or []
        self.rowcount = rowcount

    def scalar_one(self) -> Any:
        return self._scalar

    def first(self) -> Any:
        return self._rows[0] if self._rows else None

    def all(self) -> list[Any]:
        return self._rows

    def mappings(self) -> list[Any]:
        return self._rows

    def __iter__(self) -> Iterator[Any]:
        return iter(self._rows)


class RecordingSession:
    """Answers each statement of step 6 and keeps the order they came in."""

    def __init__(self, *, live_jobs: int = 0, restore_row: bool = True) -> None:
        self.statements: list[tuple[str, dict[str, Any]]] = []
        self.live_jobs = live_jobs
        self.restore_row = restore_row
        self.info: dict[str, Any] = {}

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Result:
        sql = str(getattr(statement, 'text', statement))
        self.statements.append((sql, dict(params or {})))
        if statement is runs_repo.SETTLED_XID_SQL:
            return _Result(scalar='1200')
        if statement is runs_repo.SETTLE_PHOTOS_SQL:
            return _Result(rowcount=3)
        if statement is runs_repo.SETTLE_CLAIMS_SQL:
            return _Result(rowcount=2)
        if statement is runs_repo.EXPIRE_LEASES_SQL:
            return _Result(rowcount=self.live_jobs)
        if statement is jobs_reaper._LOSE:
            batch = params['batch'] if params else jobs_reaper.BATCH
            moved = min(batch, self.live_jobs)
            self.live_jobs -= moved
            return _Result(rows=[_job_row() for _ in range(moved)])
        if statement is runs_repo.R11_ESTIMATES_SQL:
            return _Result(
                rows=[
                    SimpleNamespace(name='photos', n=52_000),
                    SimpleNamespace(name='claims', n=3_000),
                ]
            )
        if statement is runs_repo.FINISH_RESTORE_SQL:
            return _Result(rows=[(1,)] if self.restore_row else [])
        return _Result()

    def index(self, statement: Any) -> int:
        sql = str(statement.text)
        return next(i for i, (s, _p) in enumerate(self.statements) if s == sql)


def _job_row() -> dict[str, Any]:
    return {'id': uuid.uuid4(), 'attempt': 1}


@pytest.fixture(autouse=True)
def _plain_job_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs_reaper, '_to_row', lambda m: type('Row', (), dict(m))())


def test_the_horizon_is_read_before_anything_is_written_and_events_are_emptied() -> None:
    session = RecordingSession()
    settled = post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)
    assert session.index(runs_repo.SETTLED_XID_SQL) == 0
    assert session.index(runs_repo.TRUNCATE_EVENTS_SQL) == 1
    assert settled.settled_xid == '1200'
    assert (settled.photos, settled.claims) == (3, 2)


def test_both_added_xid_columns_are_settled_to_the_horizon_and_the_claims_trigger_comes_back() -> (
    None
):
    session = RecordingSession()
    post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)
    photos = session.index(runs_repo.SETTLE_PHOTOS_SQL)
    off = session.index(runs_repo.CLAIMS_TRIGGER_OFF_SQL)
    claims = session.index(runs_repo.SETTLE_CLAIMS_SQL)
    on = session.index(runs_repo.CLAIMS_TRIGGER_ON_SQL)
    assert off < claims < on
    assert session.statements[photos][1] == {'settled': '1200'}
    assert session.statements[claims][1] == {'settled': '1200'}
    assert '>= CAST(:settled AS xid8)' in runs_repo.SETTLE_PHOTOS_SQL.text
    assert '>= CAST(:settled AS xid8)' in runs_repo.SETTLE_CLAIMS_SQL.text


def test_the_phone_sync_is_settled_to_the_same_horizon_before_the_restore_row_closes() -> None:
    """Chapter 16's part of step 6 (``services/phone/restore.py``): every mark, checkpoint and floor of
    every library, at the horizon the ``added_xid`` columns were settled to."""
    session = RecordingSession()
    post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)
    sqls = [sql for sql, _params in session.statements]
    phone = [
        sqls.index(sql)
        for sql in (
            phone_sync.SETTLE_MARKS,
            phone_sync.SETTLE_CHECKPOINTS,
            phone_sync.SETTLE_FLOORS,
        )
    ]
    assert session.index(runs_repo.SETTLED_XID_SQL) < min(phone)
    assert max(phone) < session.index(runs_repo.FINISH_RESTORE_SQL)
    assert all(session.statements[i][1] == {'settled': '1200'} for i in phone)


def test_every_restored_running_job_is_moved_by_the_reapers_rule_after_its_lease_ends() -> None:
    session = RecordingSession(live_jobs=2 * jobs_reaper.BATCH + 5)
    settled = post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)
    expire = session.index(runs_repo.EXPIRE_LEASES_SQL)
    lose = session.index(jobs_reaper._LOSE)
    assert expire < lose
    assert settled.stopped_jobs == 2 * jobs_reaper.BATCH + 5
    assert session.live_jobs == 0


def test_the_gpu_reservations_of_the_jobs_just_interrupted_are_released_after_the_reaper_moves_them() -> (
    None
):
    """The arbiter's periodic task is opt-in, so step 6 itself frees the cards a restored job held."""
    session = RecordingSession(live_jobs=3)
    post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)
    release = session.index(gpu_arbiter._RELEASE_DEAD)
    assert release > session.index(jobs_reaper._LOSE)
    assert release < session.index(runs_repo.FINISH_RESTORE_SQL)
    assert session.statements[release][1] == {'live': list(gpu_arbiter._LIVE)}


def test_the_restore_row_is_closed_with_the_kept_database_and_the_size_restored() -> None:
    session = RecordingSession()
    post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)
    params = session.statements[session.index(runs_repo.FINISH_RESTORE_SQL)][1]
    assert params['run_id'] == RUN_ID
    assert params['detail'] == {
        'kept_database': {
            'name': KEPT.name,
            'size_bytes': KEPT.size_bytes,
            'created_at': KEPT.created_at,
        },
        'size_bytes': KEPT.restored_size_bytes,
        'restored_counts': {'photos': 52_000, 'claims': 3_000},
    }


def test_the_row_of_the_run_the_dump_was_taken_in_is_removed() -> None:
    """The dump holds its own run as ``running``: left there, the next backup would fail it and the prune drop
    a good backup. The reconcile lists the run again from the repository."""
    session = RecordingSession()
    post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)
    removed = [sql for sql, _ in session.statements if sql.startswith('DELETE FROM backup_runs')]
    assert len(removed) == 1
    assert "status = 'running'" in removed[0]
    assert "kind = 'backup'" in removed[0]


def test_a_restored_database_without_the_restore_row_is_refused() -> None:
    session = RecordingSession(restore_row=False)
    with pytest.raises(post_restore.PostRestoreError, match=str(RUN_ID)):
        post_restore.settle(fake_as(Session, session), RUN_ID, KEPT)


# --- against PostgreSQL (pending the wave run) -------------------------------------------------------------


@pytest.fixture
def conn(pg_env: PgDatabase) -> Iterator[Any]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as connection:
        yield connection


def _restored_library(conn: Any, pg_env: PgDatabase) -> dict[str, Any]:
    """A library as a restore from another cluster leaves it: ids above the counter, a running job, events."""
    from fixtures.job_rows import make_project

    project = make_project(pg_env)
    ahead = int(
        conn.execute('SELECT pg_snapshot_xmax(pg_current_snapshot())::text::bigint').fetchone()[0]
    )
    ahead += 1_000_000
    conn.execute('ALTER TABLE claims DISABLE TRIGGER claims_append_only')
    photo = conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, ingest_run_tag, added_xid) VALUES (%s, gen_random_uuid(), '
        "decode(repeat('00', 16), 'hex'), 'k/restored', 1, 1, 1, 1, 'x', 'bulk', 't', "
        'CAST(CAST(%s AS text) AS xid8)) RETURNING photo_key',
        (project, ahead),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, subject_crop_id, '
        "subject_bbox, subject_frame, added_xid) VALUES (%s, 'human', 'api', 'class_set', 'item', %s, "
        "gen_random_uuid(), '{0.1,0.1,0.5,0.5}'::real[], 1, CAST(CAST(%s AS text) AS xid8))",
        (project, photo, ahead),
    )
    conn.execute('ALTER TABLE claims ENABLE TRIGGER claims_append_only')
    job = conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, owner, lease_expires_at, fencing_token, '
        "attempt, max_queue_wait, requested_by) VALUES (%s, 'noop', 'jobs', 'running', 'worker-of-then', "
        "now() + interval '1 hour', 7, 1, interval '1 hour', 'test') RETURNING id",
        (project,),
    ).fetchone()[0]
    conn.execute(
        "INSERT INTO events (project_id, type, payload) VALUES (%s, 'job.state', '{}'::jsonb)",
        (project,),
    )
    # ``backup_targets`` belongs to the deployment, not to a project: the target of an earlier test of this
    # module is still there, with its restore row (a delete cascades to its runs)
    conn.execute("DELETE FROM backup_targets WHERE name = 'local'")
    target = conn.execute(
        "INSERT INTO backup_targets (name, kind, repository) VALUES ('local', 'local', '/backup/local/r') "
        'RETURNING target_key'
    ).fetchone()[0]
    conn.execute(
        "INSERT INTO backup_runs (run_id, target_key, kind, status) VALUES (%s, %s, 'restore', 'running')",
        (RUN_ID, target),
    )
    return {'project': project, 'photo': photo, 'job': job, 'ahead': ahead}


@pytest.mark.db
def test_restored_ids_above_the_counter_are_settled_and_a_rule_cursor_meets_them(
    conn: Any, pg_env: PgDatabase
) -> None:
    world = _restored_library(conn, pg_env)
    with Session(pg_env.engine('super')) as session, session.begin():
        post_restore.settle(session, RUN_ID, KEPT)
    horizon = int(
        conn.execute('SELECT pg_snapshot_xmin(pg_current_snapshot())::text::bigint').fetchone()[0]
    )
    photo_xid = int(
        conn.execute(
            'SELECT added_xid::text::bigint FROM photos WHERE photo_key = %s', (world['photo'],)
        ).fetchone()[0]
    )
    claim_xid = int(
        conn.execute(
            'SELECT added_xid::text::bigint FROM claims WHERE photo_key = %s', (world['photo'],)
        ).fetchone()[0]
    )
    assert photo_xid < world['ahead']
    assert photo_xid <= horizon
    assert claim_xid == photo_xid
    walked = conn.execute(
        automation_runs.KEYS_AFTER_SQL.text.replace(':project', '%(project)s')
        .replace(':after_xid', '%(after_xid)s')
        .replace(':after_key', '%(after_key)s')
        .replace(':n', '%(n)s'),
        {'project': world['project'], 'after_xid': '0', 'after_key': 0, 'n': 10},
    ).fetchall()
    assert [r[1] for r in walked] == [world['photo']]
    with pytest.raises(psycopg.errors.IntegrityConstraintViolation):
        conn.execute('UPDATE claims SET actor = actor WHERE photo_key = %s', (world['photo'],))


@pytest.mark.db
def test_a_restored_running_job_is_interrupted_and_its_late_fenced_write_changes_nothing(
    conn: Any, pg_env: PgDatabase
) -> None:
    world = _restored_library(conn, pg_env)
    with Session(pg_env.engine('super')) as session, session.begin():
        settled = post_restore.settle(session, RUN_ID, KEPT)
    assert settled.stopped_jobs == 1
    status = conn.execute('SELECT status FROM jobs WHERE id = %s', (world['job'],)).fetchone()[0]
    assert status == 'interrupted'
    late = conn.execute(
        "UPDATE jobs SET status = 'succeeded' WHERE id = %s AND owner = 'worker-of-then' "
        'AND fencing_token = 7 RETURNING id',
        (world['job'],),
    ).fetchone()
    assert late is None


@pytest.mark.db
def test_the_card_a_restored_job_held_is_released_with_the_job_interrupted(
    conn: Any, pg_env: PgDatabase
) -> None:
    world = _restored_library(conn, pg_env)
    conn.execute('DELETE FROM gpu_reservations')
    conn.execute('DELETE FROM gpu_devices WHERE host = %s', ('restore-test',))
    conn.execute(
        'INSERT INTO gpu_devices (gpu_uuid, host, nvml_index, name, compute_capability, '
        'memory_total_mib, hw_jpeg_decoder, driver_version, cuda_version) '
        "VALUES ('GPU-restore-a', 'restore-test', 0, 'RTX', '8.6', 49140, false, '580', '13.0')"
    )
    conn.execute(
        "INSERT INTO gpu_reservations (gpu_uuid, holder_job_id) VALUES ('GPU-restore-a', %s)",
        (world['job'],),
    )
    with Session(pg_env.engine('super')) as session, session.begin():
        post_restore.settle(session, RUN_ID, KEPT)
    assert conn.execute('SELECT count(*) FROM gpu_reservations').fetchone()[0] == 0


@pytest.mark.db
def test_the_dumps_own_run_is_gone_and_finished_runs_stay(conn: Any, pg_env: PgDatabase) -> None:
    _restored_library(conn, pg_env)
    target = conn.execute('SELECT target_key FROM backup_targets LIMIT 1').fetchone()[0]
    for status in ('running', 'succeeded'):
        conn.execute(
            'INSERT INTO backup_runs (run_id, target_key, kind, status) '
            "VALUES (%s, %s, 'backup', %s)",
            (uuid.uuid4(), target, status),
        )
    with Session(pg_env.engine('super')) as session, session.begin():
        post_restore.settle(session, RUN_ID, KEPT)
    left = conn.execute("SELECT status FROM backup_runs WHERE kind = 'backup'").fetchall()
    assert [r[0] for r in left] == ['succeeded']


@pytest.mark.db
def test_events_are_empty_and_the_restore_row_holds_the_kept_database(
    conn: Any, pg_env: PgDatabase
) -> None:
    _restored_library(conn, pg_env)
    with Session(pg_env.engine('super')) as session, session.begin():
        post_restore.settle(session, RUN_ID, KEPT)
    assert conn.execute('SELECT count(*) FROM events').fetchone()[0] == 0
    status, detail = conn.execute(
        'SELECT status, detail FROM backup_runs WHERE run_id = %s', (RUN_ID,)
    ).fetchone()
    assert status == 'succeeded'
    assert detail['kept_database']['name'] == KEPT.name
    assert detail['size_bytes'] == KEPT.restored_size_bytes
    assert set(detail['restored_counts']) == {'photos', 'claims'}
