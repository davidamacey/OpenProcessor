"""The backup run's order and refusals, against a fake restic client and a fake exported snapshot.

Offline: no database, no restic, no pg_dump. The database statements and the real exported snapshot are in
``tests/db/test_backup_run_db.py`` (pending the wave run); the gate's ``bracket`` row runs the order against
real restic and PostgreSQL.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import stat
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.clients.restic import (
    BackupSummary,
    RepoConfig,
    RepositoryLockedError,
    RepositoryMissingError,
    ResticFailedError,
    Snapshot,
    WrongPasswordError,
)
from src.config.database import DatabaseSettings
from src.db.repos.backup_targets import TargetRow
from src.domain import backup_policy as policy
from src.services.backup import reconcile, runs
from src.services.backup.manifest import SnapshotFacts
from src.services.backup.runs import BackupFailedError, Deps, RunSetup
from src.services.backup.sources import SourcePlan


RUN_ID = uuid.UUID('2b9f6d18-4c07-4e35-a3d1-8f6e0c7b5d92')
SNAPSHOT_ID = '00000004-0000001B-1'
PASSWORD = 'owner-secret-xyz'
STORE = Path('/data/store')


def _summary(
    snapshot: str, *, added: int = 10, unreadable: tuple[str, ...] = (), cut: bool = False
) -> BackupSummary:
    return BackupSummary(
        snapshot_id=snapshot,
        data_added=added,
        files_new=1,
        files_changed=0,
        files_unmodified=0,
        total_bytes_processed=1_000,
        incomplete=bool(unreadable) or cut,
        unreadable=unreadable,
        unreadable_truncated=cut,
    )


@dataclass
class FakeClient:
    """Records each call in order; ``script`` makes a call raise or return what a test needs."""

    log: list[str]
    calls: list[dict[str, Any]] = field(default_factory=list)
    config_error: Exception | None = None
    dump_error: Exception | None = None
    pass_b: BackupSummary | None = None
    on_dump: Any = None
    passes: int = 0

    def unlock(self, *, timeout_s: float) -> None:
        self.log.append('unlock')

    def cat_config(self, *, timeout_s: float) -> RepoConfig:
        self.log.append('cat_config')
        if self.config_error is not None:
            raise self.config_error
        return RepoConfig(version=2, id='repo')

    def backup_paths(
        self,
        paths: Any = (),
        *,
        tags: Any,
        timeout_s: float,
        parent: Any = None,
        files_from_raw: Any = None,
        on_progress: Any = None,
    ) -> BackupSummary:
        self.passes += 1
        name = 'pass_b' if any(str(p).endswith('/manifest') for p in paths) else 'pass_a'
        self.log.append(name)
        self.calls.append(
            {
                'call': name,
                'paths': list(paths),
                'tags': list(tags),
                'parent': parent,
                'files_from_raw': files_from_raw,
                'timeout_s': timeout_s,
            }
        )
        if name == 'pass_b' and self.pass_b is not None:
            return self.pass_b
        return _summary('aaaaaaaa' if name == 'pass_a' else 'bbbbbbbb')

    def backup_stdin_command(
        self,
        argv: Any,
        *,
        filename: str,
        tags: Any,
        timeout_s: float,
        producer_env: Any = None,
        on_progress: Any = None,
    ) -> BackupSummary:
        self.log.append('dump')
        pgpass = Path((producer_env or {})['PGPASSFILE'])
        self.calls.append(
            {
                'call': 'dump',
                'argv': list(argv),
                'filename': filename,
                'tags': list(tags),
                'env': dict(producer_env or {}),
                'pgpass_mode': stat.S_IMODE(pgpass.stat().st_mode),
                'pgpass_text': pgpass.read_text(encoding='utf-8'),
            }
        )
        if self.on_dump is not None:
            self.on_dump()
        if self.dump_error is not None:
            raise self.dump_error
        return _summary('dddddddd', added=500)


@dataclass
class FakeSnapshot:
    log: list[str]
    named: set[str] = field(default_factory=set)
    pings: int = 0
    closed: bool = False
    rows: list[str] = field(default_factory=list)
    snapshot_id: str = SNAPSHOT_ID

    @property
    def facts(self) -> SnapshotFacts:
        return SnapshotFacts(
            server_version='18.1',
            database_size_bytes=123,
            schema_revision='0034_library_backup',
            row_counts={'photos': len(self.rows)},
            originals={},
        )

    def open(self) -> None:
        self.log.append('export')

    def ping(self) -> None:
        self.pings += 1

    def named_keys(self, keys: Any) -> set[str]:
        return {k for k in keys if k in self.named}

    def close(self) -> None:
        self.closed = True
        self.log.append('close')


def _target(**over: object) -> TargetRow:
    base: dict[str, Any] = {
        'target_key': 1,
        'target_id': uuid.uuid4(),
        'name': 'local',
        'kind': 'local',
        'repository': '/backup/local/repository',
        'enabled': True,
        'time_zone': 'UTC',
        'schedule_hour': 3,
        'every_hours': 24,
        'keep_daily': 14,
        'keep_weekly': 8,
        'keep_monthly': 12,
        'include_originals': False,
        'include_state_files': True,
        'include_promoted_models': True,
        'include_install_files': False,
        'include_sources': [],
        'verify_every_days': 7,
        'check_next_group': 1,
        'check_groups': 28,
    }
    base.update(over)
    return TargetRow(**base)


@pytest.fixture
def settings(tmp_path: Path) -> DatabaseSettings:
    secrets = tmp_path / 'secrets'
    secrets.mkdir()
    (secrets / 'owner').write_text(PASSWORD + '\n', encoding='utf-8')
    return DatabaseSettings(
        host='postgres',
        direct_host='postgres',
        port=5432,
        name='openprocessor',
        app_user='op_app',
        owner_user='op_owner',
        app_password_file=secrets / 'app',
        owner_password_file=secrets / 'owner',
        super_password_file=secrets / 'super',
        vector_password_file=secrets / 'vector',
        sslmode='prefer',
        pooler='none',
        api_replicas=1,
        api_connections_total=128,
    )


def _setup(
    tmp_path: Path, settings: DatabaseSettings, plan: SourcePlan | None = None, **over: Any
) -> RunSetup:
    scratch = tmp_path / 'scratch'
    scratch.mkdir(exist_ok=True)
    values: dict[str, Any] = {
        'run_id': RUN_ID,
        'target': _target(),
        'plan': plan or SourcePlan((tmp_path / 'state',), (), ('Thumbnails are made again.',)),
        'promoted_models': (),
        'store_dir': STORE,
        'database': settings,
        'scratch': scratch,
        'last_bytes_added': None,
        'started_at': dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.UTC),
    }
    values.update(over)
    return RunSetup(**values)


def _deps(client: FakeClient, snapshot: FakeSnapshot, **over: Any) -> Deps:
    async def keys_held(keys: Any) -> set[str]:
        return set(over.get('held', set()))

    async def progress(done: int, total: int | None, stage: str) -> None:
        over.setdefault('seen', []).append((done, total, stage))

    return Deps(
        client=client,
        make_snapshot=lambda: snapshot,
        keys_held=keys_held,
        progress=progress,
        free_bytes=over.get('free_bytes', lambda _p: 10 * 1024**3),
        cancelled=over.get('cancelled', lambda: False),
    )


def _run(setup: RunSetup, deps: Deps) -> runs.RunResult:
    return asyncio.run(runs.execute(setup, deps))


# --- the order ----------------------------------------------------------------------------------------


def test_the_order_is_check_pass_a_export_dump_pass_b(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    result = _run(_setup(tmp_path, settings), _deps(client, snap))
    assert log == ['unlock', 'cat_config', 'pass_a', 'export', 'dump', 'pass_b', 'close']
    assert result.status == 'succeeded'
    assert result.db_snapshot == 'dddddddd'
    assert result.files_snapshots == ('aaaaaaaa', 'bbbbbbbb')
    assert result.schema_revision == '0034_library_backup'
    assert result.bytes_added == 10 + 500 + 10


def test_the_dump_carries_the_snapshot_and_the_policy_and_never_the_password(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    _run(_setup(tmp_path, settings), _deps(client, snap))
    dump = next(c for c in client.calls if c['call'] == 'dump')
    argv = dump['argv']
    assert argv[0] == 'pg_dump'
    assert f'--snapshot={SNAPSHOT_ID}' in argv
    assert f'--format={policy.DUMP_FORMAT}' in argv
    assert f'--compress={policy.DUMP_COMPRESSION}' in argv
    assert '--exclude-table-data=events' in argv
    assert '--no-password' in argv
    assert argv[argv.index('--username') + 1] == 'op_owner'
    assert PASSWORD not in ' '.join(argv)
    assert PASSWORD not in ' '.join(dump['tags'])
    assert dump['filename'] == 'openprocessor.dump'
    assert dump['tags'] == ['op', f'run:{RUN_ID}', 'db']


def test_the_password_reaches_pg_dump_only_through_a_private_passfile_removed_with_the_scratch(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    _run(_setup(tmp_path, settings), _deps(client, snap))
    dump = next(c for c in client.calls if c['call'] == 'dump')
    assert dump['pgpass_mode'] == 0o600
    assert dump['pgpass_text'] == f'postgres:5432:openprocessor:op_owner:{PASSWORD}\n'
    assert dump['env']['PGPASSFILE'].endswith('pgpass')
    assert PASSWORD not in ''.join(v for k, v in dump['env'].items() if k != 'PGPASSFILE')


def test_a_snapshot_id_that_could_be_a_flag_is_refused(settings: DatabaseSettings) -> None:
    with pytest.raises(ValueError, match='snapshot'):
        runs.dump_command(settings, '--file=/etc/passwd')


def test_pass_b_follows_pass_a_and_carries_the_manifest_folder_and_the_same_paths(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    setup = _setup(tmp_path, settings)
    _run(setup, _deps(client, snap))
    a, b = (c for c in client.calls if c['call'] in {'pass_a', 'pass_b'})
    assert a['parent'] is None
    assert b['parent'] == 'aaaaaaaa'
    assert a['paths'] == [str(tmp_path / 'state')]
    assert b['paths'] == [str(tmp_path / 'state'), str(setup.scratch / 'manifest')]
    assert a['tags'] == b['tags'] == ['op', f'run:{RUN_ID}', 'files']


def test_the_manifest_file_names_the_dump_pass_a_and_what_the_run_holds(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    import json

    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log, rows=['p1', 'p2'])
    setup = _setup(tmp_path, settings)
    result = _run(setup, _deps(client, snap))
    written = json.loads((setup.scratch / 'manifest' / 'manifest.json').read_text(encoding='utf-8'))
    assert written['snapshots']['db_snapshot'] == 'dddddddd'
    assert written['snapshots']['files_snapshots'] == ['aaaaaaaa']
    assert written['row_counts'] == {'photos': 2}
    assert written['excluded_table_data'] == ['events']
    assert written['schema_revision'] == '0034_library_backup'
    assert written['not_included'] == ['Thumbnails are made again.']
    assert result.manifest['snapshots']['files_snapshots'] == ['aaaaaaaa', 'bbbbbbbb']


def test_an_upload_committed_between_pass_a_and_the_export_is_in_the_manifest_and_in_pass_b(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    folder = tmp_path / 'state'
    folder.mkdir()
    (folder / 'old.jpg').write_text('x', encoding='utf-8')
    log: list[str] = []
    seen: dict[str, set[str]] = {}

    class Reading(FakeClient):
        def backup_paths(self, paths: Any = (), **kw: Any) -> BackupSummary:
            summary = super().backup_paths(paths, **kw)
            seen[self.log[-1]] = {
                p.name for f in paths if Path(f).is_dir() for p in Path(f).iterdir()
            }
            return summary

    class Uploading(FakeSnapshot):
        def open(self) -> None:
            super().open()
            (folder / 'new.jpg').write_text('y', encoding='utf-8')
            self.rows = ['old.jpg', 'new.jpg']

    client, snap = Reading(log), Uploading(log)
    result = _run(_setup(tmp_path, settings), _deps(client, snap))
    assert seen['pass_a'] == {'old.jpg'}
    assert 'new.jpg' in seen['pass_b']
    assert result.manifest['row_counts'] == {'photos': 2}


def test_no_files_to_copy_still_makes_the_dump_and_the_manifest_pass(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    empty = SourcePlan((), (), ())
    result = _run(_setup(tmp_path, settings, empty), _deps(client, snap))
    assert log == ['unlock', 'cat_config', 'export', 'dump', 'pass_b', 'close']
    assert result.files_snapshots == ('bbbbbbbb',)
    pass_b = next(c for c in client.calls if c['call'] == 'pass_b')
    assert pass_b['parent'] is None


def test_listed_files_are_given_to_both_passes_as_a_nul_separated_list(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    one, two = tmp_path / 'models' / 'a', tmp_path / 'install' / '.env'
    plan = SourcePlan((), (one, two), ())
    _run(_setup(tmp_path, settings, plan), _deps(client, snap))
    a = next(c for c in client.calls if c['call'] == 'pass_a')
    assert a['files_from_raw'].read_bytes() == f'{one}\0{two}\0'.encode()
    assert a['paths'] == []


def test_the_exported_snapshot_is_closed_after_a_good_run(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    _run(_setup(tmp_path, settings), _deps(client, snap))
    assert snap.closed


def test_the_transaction_is_kept_busy_while_the_dump_runs(
    tmp_path: Path, settings: DatabaseSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, 'KEEPALIVE_S', 0.01)
    log: list[str] = []
    gate = threading.Event()
    client = FakeClient(log, on_dump=lambda: gate.wait(1.0))

    class Releasing(FakeSnapshot):
        def ping(self) -> None:
            super().ping()
            if self.pings >= 2:
                gate.set()

    snap = Releasing(log)
    _run(_setup(tmp_path, settings), _deps(client, snap))
    assert snap.pings >= 2


# --- the refusals --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('error', 'code'),
    [
        (RepositoryMissingError('gone', exit_code=10), 'target_missing'),
        (WrongPasswordError('bad', exit_code=12), 'wrong_password'),
        (RepositoryLockedError('locked', exit_code=11), 'repository_locked'),
    ],
)
def test_a_repository_that_will_not_open_stops_the_run_before_anything_is_copied(
    tmp_path: Path, settings: DatabaseSettings, error: Exception, code: str
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log, config_error=error), FakeSnapshot(log)
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, snap))
    assert raised.value.code == code
    assert log == ['unlock', 'cat_config']
    assert not hasattr(client, 'init')


def test_a_restic_failure_with_no_reason_of_its_own_still_carries_a_code(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    # The 3 Dec gate: restic's cat config failed in the client, the run row was written with error_code NULL.
    log: list[str] = []
    client = FakeClient(log, config_error=ResticFailedError('restic cat gave no config'))
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, FakeSnapshot(log)))
    assert raised.value.code == 'backup_interrupted'
    assert str(raised.value) == 'backup_interrupted'


def test_a_cancelled_run_carries_the_interrupted_code(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    snap = FakeSnapshot(log)
    deps = _deps(FakeClient(log), snap, cancelled=lambda: True)
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), deps)
    assert raised.value.code == 'backup_interrupted'


def test_the_interrupted_code_has_its_words_and_is_on_the_wire_list() -> None:
    from typing import get_args

    from src.domain import backup_words as words
    from src.schemas.curation import backup as wire

    assert words.INTERRUPTED_CODE in get_args(wire.BackupErrorCode)
    assert words.ERROR_WORDS[words.INTERRUPTED_CODE] == words.INTERRUPTED


def test_a_local_target_with_too_little_room_is_refused_and_leaves_no_snapshot(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log), FakeSnapshot(log)
    deps = _deps(client, snap, free_bytes=lambda _p: runs.MIN_FREE_BYTES - 1)
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), deps)
    assert raised.value.code == 'target_full'
    assert log == ['unlock', 'cat_config']


def test_the_room_a_target_needs_is_twice_the_last_runs_bytes_when_that_is_more_than_a_gigabyte(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    big = 5 * 1024**3
    deps = _deps(FakeClient(log), FakeSnapshot(log), free_bytes=lambda _p: 2 * big - 1)
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings, last_bytes_added=big), deps)
    assert raised.value.code == 'target_full'
    deps = _deps(FakeClient(log), FakeSnapshot(log), free_bytes=lambda _p: 2 * big)
    assert _run(_setup(tmp_path, settings, last_bytes_added=big), deps).status == 'succeeded'


def test_a_remote_target_is_not_asked_for_free_space(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    asked: list[Path] = []

    def free(path: Path) -> int:
        asked.append(path)
        return 0

    setup = _setup(
        tmp_path, settings, target=_target(kind='s3', repository='s3:https://s3.example/bucket')
    )
    assert (
        _run(setup, _deps(FakeClient(log), FakeSnapshot(log), free_bytes=free)).status
        == 'succeeded'
    )
    assert asked == []


def test_a_failing_pg_dump_leaves_no_database_snapshot_and_a_failed_run(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client = FakeClient(log, dump_error=ResticFailedError('pg_dump exited 1', exit_code=1))
    snap = FakeSnapshot(log)
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, snap))
    assert raised.value.code == 'dump_failed'
    assert raised.value.db_snapshot is None
    assert raised.value.files_snapshots == ('aaaaaaaa',)
    assert log == ['unlock', 'cat_config', 'pass_a', 'export', 'dump', 'close']
    assert snap.closed


# --- the unreadable files ------------------------------------------------------------------------------


def _key(sha: str = 'a') -> str:
    return f'store/projects/1/originals/{sha * 2}/{sha * 64}'


def _path(sha: str = 'a') -> str:
    return str(STORE / _key(sha).removeprefix('store/'))


def _bad_pass_b(*paths: str, cut: bool = False) -> BackupSummary:
    return _summary('bbbbbbbb', unreadable=paths, cut=cut)


def test_a_file_the_manifest_does_not_name_is_no_loss_the_run_is_partial(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client, snap = FakeClient(log, pass_b=_bad_pass_b(_path())), FakeSnapshot(log, named=set())
    result = _run(_setup(tmp_path, settings), _deps(client, snap))
    assert result.status == 'partial'
    assert result.manifest['unreadable'] == [_path()]


def test_a_named_file_erased_inside_the_run_makes_the_run_partial(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client = FakeClient(log, pass_b=_bad_pass_b(_path()))
    snap = FakeSnapshot(log, named={_key()})
    result = _run(_setup(tmp_path, settings), _deps(client, snap, held=set()))
    assert result.status == 'partial'


def test_a_named_file_whose_photo_is_still_in_the_library_is_a_failed_run(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client = FakeClient(log, pass_b=_bad_pass_b(_path()))
    snap = FakeSnapshot(log, named={_key()})
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, snap, held={_key()}))
    assert raised.value.code == 'source_unreadable'
    assert raised.value.db_snapshot == 'dddddddd'


def test_an_unreadable_file_that_is_not_an_original_is_a_failed_run(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client = FakeClient(log, pass_b=_bad_pass_b('/var/lib/openprocessor/projects/p/dataset.zip'))
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, FakeSnapshot(log)))
    assert raised.value.code == 'source_unreadable'


def test_a_cut_list_of_unreadable_files_cannot_be_judged_and_fails(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client = FakeClient(log, pass_b=_bad_pass_b(cut=True))
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, FakeSnapshot(log)))
    assert raised.value.code == 'source_unreadable'


# --- what the reconcile of a database without the run's row makes of the repository ----------------------


@dataclass
class Keeping(FakeClient):
    """Also keeps the snapshots a repository would hold, each with its tags and paths."""

    held_snapshots: list[Snapshot] = field(default_factory=list)
    after_last_pass: list[Snapshot] = field(default_factory=list)
    marker_error: Exception | None = None

    def _hold(self, tags: Any, paths: Any) -> None:
        n = len(self.held_snapshots)
        self.held_snapshots.append(
            Snapshot(
                id=f'{n:08x}',
                time=dt.datetime(2026, 12, 1, 3, n, tzinfo=dt.UTC),
                tags=tuple(tags),
                paths=tuple(str(p) for p in paths),
                hostname='openprocessor',
            )
        )

    def backup_paths(self, paths: Any = (), **kw: Any) -> BackupSummary:
        if 'failed' in kw['tags']:
            if self.marker_error is not None:
                raise self.marker_error
            assert all(Path(p).is_file() for p in paths)
            self._hold(kw['tags'], paths)
            return _summary('ffffffff')
        summary = super().backup_paths(paths, **kw)
        self._hold(kw['tags'], paths)
        if self.log[-1] == 'pass_b':
            self.after_last_pass = list(self.held_snapshots)
        return summary

    def backup_stdin_command(self, argv: Any, **kw: Any) -> BackupSummary:
        summary = super().backup_stdin_command(argv, **kw)
        self._hold(kw['tags'], [f'/{kw["filename"]}'])
        return summary


def _points(snapshots: list[Snapshot]) -> list[uuid.UUID]:
    return [p.run_id for p in reconcile.points_of(snapshots)[0]]


def test_a_run_that_ends_source_unreadable_after_its_last_pass_is_no_restore_point(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client = Keeping(log, pass_b=_bad_pass_b('/var/lib/openprocessor/projects/p/dataset.zip'))
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, FakeSnapshot(log)))
    assert raised.value.code == 'source_unreadable'
    assert _points(client.held_snapshots) == []
    # a worker killed here wrote nothing more: what the repository then holds is a restore point
    assert _points(client.after_last_pass) == [RUN_ID]


def test_a_run_that_fails_while_it_judges_its_unreadable_files_is_no_restore_point(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    class Losing(FakeSnapshot):
        def named_keys(self, keys: Any) -> set[str]:
            raise OSError('the connection is gone')

    log: list[str] = []
    client = Keeping(log, pass_b=_bad_pass_b(_path()))
    with pytest.raises(BackupFailedError):
        _run(_setup(tmp_path, settings), _deps(client, Losing(log)))
    assert _points(client.held_snapshots) == []


def test_a_snapshot_that_will_not_close_does_not_cost_the_failed_marker(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    class Dead(FakeSnapshot):
        def close(self) -> None:
            raise OSError('the connection is gone')

    log: list[str] = []
    client = Keeping(log, pass_b=_bad_pass_b(cut=True))
    with pytest.raises((BackupFailedError, OSError)):
        _run(_setup(tmp_path, settings), _deps(client, Dead(log)))
    assert _points(client.held_snapshots) == []


def test_a_good_run_and_a_partial_one_are_restore_points(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    for n, pass_b in enumerate((None, _bad_pass_b(_path()))):
        folder = tmp_path / str(n)
        folder.mkdir()
        client = Keeping(log, pass_b=pass_b)
        _run(_setup(folder, settings), _deps(client, FakeSnapshot(log)))
        assert _points(client.held_snapshots) == [RUN_ID]


def test_the_failed_marker_is_a_path_of_its_own_so_retention_never_thins_it(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    # `forget --group-by host,paths` keeps the newest snapshot of every group: a group of one is never removed,
    # so the marker stays as long as the dump it marks, which shares one group with every other run's dump.
    log: list[str] = []
    client = Keeping(log, pass_b=_bad_pass_b(cut=True))
    with pytest.raises(BackupFailedError):
        _run(_setup(tmp_path, settings), _deps(client, FakeSnapshot(log)))
    [marker] = [s for s in client.held_snapshots if 'failed' in s.tags]
    assert marker.tags == ('op', f'run:{RUN_ID}', 'failed')
    [path] = marker.paths
    assert str(RUN_ID) in path


def test_a_marker_that_cannot_be_written_leaves_the_runs_own_failure(
    tmp_path: Path, settings: DatabaseSettings
) -> None:
    log: list[str] = []
    client = Keeping(
        log,
        pass_b=_bad_pass_b(cut=True),
        marker_error=ResticFailedError('the repository is gone', exit_code=1),
    )
    with pytest.raises(BackupFailedError) as raised:
        _run(_setup(tmp_path, settings), _deps(client, FakeSnapshot(log)))
    assert raised.value.code == 'source_unreadable'


def test_this_module_starts_no_restic_and_runs_pg_dump_only_as_an_argument_list() -> None:
    text = Path(runs.__file__).read_text(encoding='utf-8')
    assert 'subprocess' not in text
    assert "'restic'" not in text
