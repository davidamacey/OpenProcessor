"""The restore's prepare: refusals before anything is made, the order of the steps, the journal it leaves.

Offline: fake collaborators record what was done; the real maintenance file is written in a temporary folder.
Against PostgreSQL (``-m db``, pending the wave run): the access list and role settings of the live database land
on the restore database, and a target added after the dump is in the restored database.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.clients import task_queue
from src.clients.restic import ResticClient
from src.config.database import DatabaseSettings
from src.config.job_kinds import KINDS
from src.db.repos import backup_runs as runs_repo
from src.db.repos.backup_runs import RunRow
from src.db.repos.backup_targets import TargetRow
from src.domain import backup_policy as policy, backup_words as words
from src.services.backup import maintenance_writer as writer, restore, swap
from src.utils import maintenance_state
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fixtures.postgres import PgDatabase

LIVE = 'openprocessor'
STAMP = '20261201030000'
T0 = dt.datetime(2026, 11, 30, 3, 9, tzinfo=dt.UTC)
TARGET = TargetRow(
    target_key=1,
    target_id=uuid.UUID('9a4c2e71-3b8d-4f06-8e15-c7d0b2a6f394'),
    name='local',
    kind='local',
    repository='/backup/local/repository',
    enabled=True,
    time_zone='UTC',
    schedule_hour=3,
    every_hours=24,
    keep_daily=14,
    keep_weekly=8,
    keep_monthly=12,
    include_originals=False,
    include_state_files=True,
    include_promoted_models=True,
    include_install_files=False,
    include_sources=[],
    verify_every_days=7,
    check_next_group=1,
    check_groups=28,
)
POINT = RunRow(
    run_key=7,
    run_id=uuid.UUID('2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92'),
    target_key=1,
    target_id=TARGET.target_id,
    job_id=None,
    kind='backup',
    status='succeeded',
    started_at=T0,
    finished_at=T0,
    db_snapshot='d' * 64,
    files_snapshots=['a' * 64],
    schema_revision='0034_library_backup',
    manifest={
        'database_size_bytes': 1000,
        'row_counts': {'photos': 3, 'claims': 2, 'events': 9},
        'excluded_table_data': ['events'],
    },
    bytes_added=10,
    error_code=None,
    verified_at=None,
    verify=None,
    forgotten_at=None,
    detail=None,
)
REQUEST = restore.PrepareRequest(
    run_id=uuid.UUID('5d0f3c1a-7e2b-4a69-9c84-1b6e2d7f0a35'),
    target=TARGET,
    point=POINT,
    live=LIVE,
    stamp=STAMP,
    live_targets=({'name': 'local'},),
)


PAUSED = ('0d0c2f0e-1111-4222-8333-444455556666', None)


def _drains(done: list[str], paused: list[Any]) -> None:
    done.append('drain')
    paused.append(PAUSED)


@dataclass
class Fake:
    kept: list[str] = field(default_factory=list)
    free: int = 10**12
    total: int = 10**12
    counts: dict[str, int] = field(default_factory=lambda: {'photos': 3, 'claims': 2, 'events': 0})
    fail_at: str | None = None
    done: list[str] = field(default_factory=list)

    def step(self, name: str, result: Any = None) -> Any:
        self.done.append(name)
        if self.fail_at == name:
            raise restore.PrepareError(None, f'{name} failed')
        return result

    def _drain(self, paused: list[Any]) -> None:
        paused.append(PAUSED)
        self.step('drain')

    def _resume(self, paused: Any) -> None:
        if paused:
            held = maintenance_state.load(maintenance_state.state_path())
            self.done.append(f'resume:{list(paused)}:held={held is not None}')

    def deps(self) -> restore.PrepareDeps:
        return restore.PrepareDeps(
            kept_databases=lambda: self.step('kept', list(self.kept)),
            drop_leftovers=lambda: self.step('leftovers'),
            free_and_total=lambda: self.step('space', (self.free, self.total)),
            restore=lambda r: self.step(f'restore:{r.restore_db}'),
            copy_database_settings=lambda r: self.step('settings'),
            count=lambda r: self.step('count', dict(self.counts)),
            drain=self._drain,
            resume=self._resume,
            seed=lambda r: self.step('seed'),
            drop=lambda name: self.step(f'drop:{name}'),
            send_swap=lambda run_id: self.step(f'swap:{run_id}'),
        )


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    return path


def test_a_prepared_restore_leaves_the_journal_at_step_0_and_sends_the_swap(
    state_file: Path,
) -> None:
    fake = Fake()
    journal = restore.prepare(REQUEST, fake.deps())
    restore_db, before_db = f'{LIVE}_restore_{STAMP}', f'{LIVE}_before_{STAMP}'
    assert fake.done == [
        'kept',
        'leftovers',
        'space',
        f'restore:{restore_db}',
        'settings',
        'count',
        'drain',
        'seed',
        f'swap:{REQUEST.run_id}',
    ]
    held = maintenance_state.load(state_file)
    assert held is not None
    assert held.state.level == 'read_only'
    assert held.journal is not None
    assert held.journal.model_dump(exclude={'updated_at'}) == journal.model_dump(
        exclude={'updated_at'}
    )
    assert (journal.step, journal.restore_db, journal.before_db) == (0, restore_db, before_db)
    assert held.journal.paused_jobs == [PAUSED]  # a swap that rolls back resumes them
    assert journal.target_id == str(TARGET.target_id)


def test_a_broker_that_refuses_the_swap_leaves_the_prepare_done_for_the_tick(
    state_file: Path,
) -> None:
    fake = Fake()

    def refuse(_run_id: str) -> None:
        raise task_queue.QueueUnavailableError('cannot publish op.backup.swap')

    journal = restore.prepare(REQUEST, replace(fake.deps(), send_swap=refuse))
    held = maintenance_state.load(state_file)
    assert held is not None
    assert held.journal is not None
    assert held.journal.run_id == journal.run_id
    assert not any(d.startswith('drop:') for d in fake.done)


def test_a_kept_database_is_refused_before_anything_is_made(state_file: Path) -> None:
    fake = Fake(kept=[f'{LIVE}_before_20261101030000'])
    with pytest.raises(restore.PrepareError) as refused:
        restore.prepare(REQUEST, fake.deps())
    assert refused.value.code == 'kept_database_exists'
    assert fake.done == ['kept']
    assert not state_file.exists()


def test_a_restore_already_holding_maintenance_is_refused_before_anything_is_made(
    state_file: Path,
) -> None:
    writer.enter('read_only', 'restore', 'another-run')
    fake = Fake()
    with pytest.raises(restore.PrepareError) as refused:
        restore.prepare(REQUEST, fake.deps())
    assert refused.value.code == 'restore_running'
    assert fake.done == ['kept']
    assert maintenance_state.restore_held()


def test_too_little_room_on_the_database_disk_refuses_and_leaves_maintenance(
    state_file: Path,
) -> None:
    fake = Fake(total=10**6)
    assert restore.space_needed(1000, 10**6) == int(1000 * policy.SPACE_FACTOR + 10**6 * 0.05)
    fake.free = restore.space_needed(1000, 10**6) - 1
    with pytest.raises(restore.PrepareError) as refused:
        restore.prepare(REQUEST, fake.deps())
    assert refused.value.code == 'not_enough_space'
    assert not any(d.startswith('restore:') for d in fake.done)
    assert fake.done[-1] == f'drop:{LIVE}_restore_{STAMP}'
    assert not state_file.exists()


def test_a_count_that_differs_from_the_manifest_drops_the_copy_and_leaves_maintenance(
    state_file: Path,
) -> None:
    fake = Fake(counts={'photos': 2, 'claims': 2, 'events': 0})
    with pytest.raises(restore.PrepareError) as refused:
        restore.prepare(REQUEST, fake.deps())
    assert refused.value.code == 'verify_mismatch'
    assert 'photos: 2 restored, 3 recorded' in str(refused.value)
    assert 'seed' not in fake.done
    assert fake.done[-1] == f'drop:{LIVE}_restore_{STAMP}'
    assert not state_file.exists()


@pytest.mark.parametrize(
    'failing', ['leftovers', f'restore:{LIVE}_restore_{STAMP}', 'settings', 'drain', 'seed']
)
def test_any_failure_after_read_only_drops_the_restore_database_and_sends_no_swap(
    state_file: Path, failing: str
) -> None:
    fake = Fake(fail_at=failing)
    with pytest.raises(restore.PrepareError):
        restore.prepare(REQUEST, fake.deps())
    if failing in ('drain', 'seed'):  # what the drain paused runs again, once maintenance is over
        assert fake.done.pop() == f'resume:[{PAUSED}]:held=False'
    assert not any(d.startswith('resume:') for d in fake.done)
    assert fake.done[-1] == f'drop:{LIVE}_restore_{STAMP}'
    assert not any(d.startswith('swap:') for d in fake.done)
    assert not state_file.exists()


def test_a_live_name_too_long_for_the_restore_names_is_refused_before_anything(
    state_file: Path,
) -> None:
    fake = Fake()
    long = replace(REQUEST, live='x' * 50)
    with pytest.raises(restore.PrepareError, match='too long'):
        restore.prepare(long, fake.deps())
    assert fake.done == []


def test_a_pooler_or_a_second_host_is_in_the_path() -> None:
    base = DatabaseSettings.from_env()
    assert not restore.pooler_in_path(replace(base, pooler='none', direct_host=base.host))
    assert restore.pooler_in_path(replace(base, pooler='pgbouncer', direct_host=base.host))
    assert restore.pooler_in_path(
        replace(base, pooler='none', host='pgbouncer', direct_host='postgres')
    )


def test_an_unreadable_maintenance_file_counts_as_a_restore_under_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: tmp_path / 'gone' / 'state.json')
    assert maintenance_state.restore_held()


def test_the_confirmation_is_the_phrase_the_screen_serves() -> None:
    assert restore.confirm_phrase(POINT, TARGET) == words.RESTORE_CONFIRM_WORD


def test_every_refusal_the_prepare_raises_has_served_words() -> None:
    for code in (
        'restore_running',
        'kept_database_exists',
        'backup_queue_paused',
        'pooler_in_path',
    ):
        assert words.ERROR_WORDS[code]
    assert words.ERROR_WORDS['schema_too_new']


def test_the_target_copy_names_every_column_the_targets_read() -> None:
    from src.db.repos import backup_targets as targets_repo

    columns = {c.strip() for c in targets_repo.COLUMNS.split(',')} - {'target_key'}
    assert set(runs_repo.TARGET_FIELDS) == columns


def test_list_settings_are_written_back_as_one_literal_each() -> None:
    statement = runs_repo.setting_statement(LIVE, 'op_app', 'search_path="$user", public, vec')
    rendered = statement.as_string(None)
    assert rendered == (
        'ALTER ROLE "op_app" IN DATABASE "openprocessor" SET "search_path" TO '
        "'$user', 'public', 'vec'"
    )
    other = runs_repo.setting_statement(LIVE, None, 'work_mem=64MB').as_string(None)
    assert other == 'ALTER DATABASE "openprocessor" SET "work_mem" TO \'64MB\''


# --- against PostgreSQL (pending the wave run) -------------------------------------------------------------


@pytest.fixture
def restore_db(pg_env: PgDatabase) -> Iterator[str]:
    name = f'{pg_env.settings.name}_restore_{STAMP}'
    with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}" TEMPLATE "{pg_env.settings.name}"')
    try:
        yield name
    finally:
        with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.mark.db
def test_the_live_access_list_and_role_settings_land_on_the_restore_database(
    pg_env: PgDatabase, restore_db: str, tmp_path: Path
) -> None:
    live = pg_env.settings.name
    with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
        conn.execute(f'REVOKE TEMPORARY ON DATABASE "{live}" FROM PUBLIC')
        conn.execute(f'ALTER ROLE op_app IN DATABASE "{live}" SET work_mem = \'48MB\'')
        conn.execute(f'ALTER DATABASE "{live}" SET statement_timeout = \'90s\'')
    request = replace(REQUEST, live=live)
    deps = restore.LiveDeps(pg_env.settings, TARGET, tmp_path)
    deps.copy_database_settings(request)
    with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
        acl: dict[str, str] = dict(
            conn.execute(
                'SELECT datname, datacl::text FROM pg_database WHERE datname = ANY(%s)',
                ([live, restore_db],),
            ).fetchall()
        )
        assert acl[restore_db] == acl[live]
        assert runs_repo.database_role_settings(
            conn, restore_db
        ) == runs_repo.database_role_settings(conn, live)
        spec = conn.execute(
            'SELECT datcollate, datctype, datlocprovider FROM pg_database WHERE datname = ANY(%s) '
            'GROUP BY 1, 2, 3',
            ([live, restore_db],),
        ).fetchall()
        assert len(spec) == 1


@pytest.mark.db
def test_a_target_added_after_the_dump_is_in_the_restored_database(
    pg_env: PgDatabase, restore_db: str, tmp_path: Path
) -> None:
    later = replace(TARGET, target_id=uuid.uuid4(), name='nas', repository='rest:http://nas:8000/')
    request = replace(
        REQUEST,
        live=pg_env.settings.name,
        live_targets=(restore.target_document(TARGET), restore.target_document(later)),
    )
    deps = restore.LiveDeps(pg_env.settings, TARGET, tmp_path)
    deps.seed(request)
    conninfo = pg_env.server.conninfo(restore_db)
    with psycopg.connect(conninfo, autocommit=True) as conn:
        names = {r[0] for r in conn.execute('SELECT name FROM backup_targets').fetchall()}
        row = conn.execute(
            'SELECT kind, status, detail FROM backup_runs WHERE run_id = %s', (REQUEST.run_id,)
        ).fetchone()
    assert {'local', 'nas'} <= names
    assert row is not None
    assert row[:2] == ('restore', 'running')
    assert row[2]['point'] == str(POINT.run_id)
    assert row[2]['accounts']['summary']
    assert swap.started_at(STAMP).tzinfo is not None


# --- undo: the job hands the kept database to the executor ----------------------------------------------------


@dataclass
class FinishFake:
    done: list[str] = field(default_factory=list)
    seed_fails: bool = False

    def deps(self) -> Any:
        from src.services.backup import finish

        def seed(request: Any) -> None:
            if self.seed_fails:
                raise RuntimeError('the kept database refused the row')
            self.done.append(f'seed:{request.kept.name}')

        return finish.FinishDeps(
            open_kept=lambda name: self.done.append(f'open:{name}'),
            drain=lambda paused: _drains(self.done, paused),
            resume=lambda paused: self.done.append(f'resume:{list(paused)}') if paused else None,
            seed_undo=seed,
            send_swap=lambda run_id: self.done.append(f'swap:{run_id}'),
            drop_kept=lambda name: self.done.append(f'drop:{name}'),
        )


def _undo_request() -> Any:
    from src.services.backup import finish

    return finish.UndoRequest(
        run_id=uuid.UUID('6f1e2d3c-4b5a-4968-8776-5a4b3c2d1e0f'),
        kept=finish.Kept(
            name=f'{LIVE}_before_{STAMP}',
            target_id=uuid.uuid4(),
            restored_at=dt.datetime(2026, 12, 1, 3, tzinfo=dt.UTC),
        ),
        live=LIVE,
        stamp='20261202090000',
        live_targets=(),
    )


def test_an_undo_swaps_the_names_in_its_journal_and_sends_the_executor(state_file: Path) -> None:
    from src.services.backup import finish

    fake = FinishFake()
    request = _undo_request()
    journal = finish.undo(request, fake.deps())
    assert journal.restore_db == request.kept.name
    assert journal.before_db == f'{LIVE}_undone_20261202090000'
    assert swap.is_undo(journal, LIVE)
    assert fake.done == [
        f'open:{request.kept.name}',
        'drain',
        f'seed:{request.kept.name}',
        f'swap:{request.run_id}',
    ]
    held = maintenance_state.load(state_file)
    assert held is not None
    assert held.journal is not None
    assert (held.journal.step, held.journal.restore_db, held.journal.before_db) == (
        0,
        journal.restore_db,
        journal.before_db,
    )


@pytest.mark.parametrize(('running', 'stops'), [([2, 1, 0], True), ([1] * 10_000, False)])
def test_the_drain_waits_for_requests_then_for_running_work(
    monkeypatch: pytest.MonkeyPatch, running: list[int], stops: bool
) -> None:
    from src.domain import backup_policy as policy
    from src.domain.job_failure import JobFailedError

    now = [0.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    left = iter(running)
    first = [PAUSED]
    monkeypatch.setattr(swap, 'pause_work', lambda: (next(left), [first.pop()] if first else []))
    paused: list[Any] = []

    if stops:
        swap.drain_running_work(paused, sleep=sleep, clock=lambda: now[0])
        assert slept == [policy.DRAIN_S, swap.QUIESCE_POLL_S, swap.QUIESCE_POLL_S]
    else:
        with pytest.raises(JobFailedError) as failed:
            swap.drain_running_work(paused, sleep=sleep, clock=lambda: now[0])
        assert failed.value.code == 'jobs_still_running'
    assert paused == [PAUSED]  # the caller resumes these when the restore does not happen


class _Jobs:
    """The job service and the live-work read, for the drain's own two steps."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, running: list[Any]) -> None:
        self.asked: list[tuple[str, Any]] = []
        self.changed: dict[Any, bool] = {}
        self.withdrawn: set[Any] = set()

        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield None

        @contextlib.asynccontextmanager
        async def tx(*_args: Any) -> Any:
            yield

        async def live_work(_session: Any) -> list[Any]:
            return running

        async def pause(_session: Any, job_id: Any, _project: Any, **_kw: Any) -> Any:
            self.asked.append(('pause', job_id))
            return SimpleNamespace(changed=self.changed.get(job_id, True))

        async def cancel(_session: Any, job_id: Any, _project: Any, **_kw: Any) -> Any:
            self.asked.append(('cancel', job_id))

        async def withdraw(_session: Any, job_id: Any, _project: Any) -> bool:
            self.asked.append(('withdraw', job_id))
            return job_id in self.withdrawn

        async def resume(_session: Any, job_id: Any, _project: Any) -> None:
            self.asked.append(('resume', job_id))

        monkeypatch.setattr(swap, 'async_session_factory', lambda: session)
        monkeypatch.setattr(swap, 'deployment_tx', tx)
        monkeypatch.setattr(swap.runs_repo, 'live_work', live_work)
        monkeypatch.setattr(swap, 'pause_job', pause)
        monkeypatch.setattr(swap, 'cancel_job', cancel)
        monkeypatch.setattr(swap, 'withdraw_pause', withdraw)
        monkeypatch.setattr(swap, 'resume_job', resume)


def test_the_drain_pauses_what_can_resume_and_cancels_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pausable = next(n for n, k in KINDS.items() if k.pausable)
    other = next(n for n, k in KINDS.items() if not k.pausable)
    ours, theirs, lasting = (uuid.UUID(int=n) for n in (1, 2, 3))
    running = [
        SimpleNamespace(id=ours, project_id=None, kind=pausable, status='running'),
        SimpleNamespace(id=theirs, project_id=None, kind=pausable, status='running'),
        SimpleNamespace(id=lasting, project_id=None, kind=other, status='running'),
    ]
    jobs = _Jobs(monkeypatch, running)
    jobs.changed[theirs] = False  # a person had already asked it to pause

    live, paused = asyncio.run(swap._pause_work())

    assert live == 3
    assert paused == [(str(ours), None)]
    assert jobs.asked == [('pause', ours), ('pause', theirs)]


def test_resuming_takes_back_a_pause_not_yet_obeyed_or_resumes_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    running, paused = uuid.UUID(int=1), uuid.UUID(int=2)
    jobs = _Jobs(monkeypatch, [])
    jobs.withdrawn = {running}

    asyncio.run(swap._resume_jobs([(str(running), None), (str(paused), str(running))]))

    assert jobs.asked == [('withdraw', running), ('withdraw', paused), ('resume', paused)]


def test_an_undo_refuses_while_a_restore_holds_the_install(state_file: Path) -> None:
    from src.domain.job_failure import JobFailedError
    from src.services.backup import finish

    writer.enter('read_only', 'restore', 'another')
    fake = FinishFake()
    with pytest.raises(JobFailedError) as refused:
        finish.undo(_undo_request(), fake.deps())
    assert refused.value.code == 'restore_running'
    assert fake.done == []


def test_an_undo_that_cannot_seed_leaves_maintenance_and_sends_nothing(state_file: Path) -> None:
    from src.services.backup import finish

    fake = FinishFake(seed_fails=True)
    with pytest.raises(RuntimeError):
        finish.undo(_undo_request(), fake.deps())
    assert not any(d.startswith('swap:') for d in fake.done)
    assert fake.done[-1] == f'resume:[{PAUSED}]'
    assert not state_file.exists()


# --- the manifest: the row's, else the one the run wrote into its last file copy ---------------------------------


@dataclass
class ManifestRestic:
    """A restic stand-in that holds one run's file snapshots and the manifest each copy carries."""

    held: list[Any] = field(default_factory=list)
    content: dict[str, bytes] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    def snapshots(self, *, timeout_s: float, tags: Any = ()) -> list[Any]:
        self.calls.append(f'snapshots:{",".join(tags)}')
        return list(self.held)

    def dump(self, snapshot: str, file: str, target: Path, *, timeout_s: float) -> None:
        self.calls.append(f'dump:{snapshot}:{file}')
        target.write_bytes(self.content[f'{snapshot}:{file}'])


def _snapshot(snapshot_id: str, minute: int, paths: tuple[str, ...]) -> Any:
    from src.clients.restic import Snapshot

    return Snapshot(
        id=snapshot_id,
        time=T0 + dt.timedelta(minutes=minute),
        tags=('op', 'files'),
        paths=paths,
        hostname='openprocessor',
    )


MANIFEST_DIR = '/var/lib/openprocessor/scratch/jobs/0b2c0000-0000-4000-8000-000000000000/manifest'
COMPLETE = {'database_size_bytes': 1000, 'row_counts': {'photos': 3}, 'excluded_table_data': []}


def test_a_point_with_its_manifest_reads_nothing_from_the_repository(tmp_path: Path) -> None:
    client = ManifestRestic()
    assert restore.manifest_of(fake_as(ResticClient, client), POINT, tmp_path) == POINT.manifest
    assert client.calls == []


def test_a_reconciled_point_reads_the_manifest_of_its_last_file_copy(tmp_path: Path) -> None:
    import json

    first = _snapshot('a' * 8, 0, ('/store/projects',))
    last = _snapshot('b' * 8, 40, ('/store/projects', MANIFEST_DIR))
    client = ManifestRestic(
        held=[last, first],
        content={f'{"b" * 8}:{MANIFEST_DIR}/manifest.json': json.dumps(COMPLETE).encode()},
    )
    point = replace(POINT, manifest=None)
    assert restore.manifest_of(fake_as(ResticClient, client), point, tmp_path) == COMPLETE
    assert client.calls[0] == f'snapshots:op,run:{POINT.run_id},files'
    assert client.calls[1] == f'dump:{"b" * 8}:{MANIFEST_DIR}/manifest.json'
    assert list(tmp_path.iterdir()) == []


def test_the_manifest_is_found_when_the_clock_stepped_back_inside_the_run(tmp_path: Path) -> None:
    import json

    first = _snapshot('a' * 8, 40, ('/store/projects',))
    last = _snapshot('b' * 8, 0, ('/store/projects', MANIFEST_DIR))
    client = ManifestRestic(
        held=[first, last],
        content={f'{"b" * 8}:{MANIFEST_DIR}/manifest.json': json.dumps(COMPLETE).encode()},
    )
    point = replace(POINT, manifest=None)
    assert restore.manifest_of(fake_as(ResticClient, client), point, tmp_path) == COMPLETE


@pytest.mark.parametrize(
    ('snapshots', 'content'),
    [
        ([], {}),
        ([('b' * 8, ('/store/projects',))], {}),
        ([('b' * 8, (MANIFEST_DIR,))], {'row_counts': {'photos': 3}}),
        ([('b' * 8, (MANIFEST_DIR,))], None),
    ],
    ids=['no_file_copy', 'no_manifest_folder', 'no_database_size', 'unreadable'],
)
def test_a_point_without_a_complete_manifest_is_refused(
    tmp_path: Path, snapshots: list[tuple[str, tuple[str, ...]]], content: Any
) -> None:
    import json

    client = ManifestRestic(
        held=[_snapshot(s, i, p) for i, (s, p) in enumerate(snapshots)],
        content={
            f'{s}:{MANIFEST_DIR}/manifest.json': b'{not json'
            if content is None
            else json.dumps(content).encode()
            for s, _ in snapshots
        },
    )
    with pytest.raises(restore.PrepareError) as refused:
        restore.manifest_of(fake_as(ResticClient, client), replace(POINT, manifest=None), tmp_path)
    assert refused.value.code == 'verify_mismatch'
    assert words.RESTORE_NO_MANIFEST in str(refused.value)


def test_the_prepare_refuses_a_point_without_a_manifest_before_it_makes_anything(
    state_file: Path,
) -> None:
    fake = Fake()
    request = replace(REQUEST, point=replace(POINT, manifest={'row_counts': {'photos': 3}}))
    with pytest.raises(restore.PrepareError) as refused:
        restore.prepare(request, fake.deps())
    assert refused.value.code == 'verify_mismatch'
    assert not any(d.startswith('restore:') or d == 'space' for d in fake.done)
    assert not state_file.exists()
