"""The verify of a backup copy, without a database or a real restic (the statements are in
``tests/db/test_backup_verify_db.py`` and ``tests/db/test_backup_plans.py``, pending the wave run).

The two corruption bars the gate's kit cannot plant are here: a flipped byte in the repository fails the check, and a
truncated dump or a dump of a newer schema fails the restore test with its served reason. The order is: restore on the
scratch server, count, hash a sample, and always drop the scratch database.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from src.clients.restic import (
    RepositoryDamagedError,
    RepositoryLockedError,
    RepositoryMissingError,
    ResticClient,
    ResticRepo,
    ResticTimeoutError,
)
from src.config.database import DatabaseSettings
from src.core.exceptions import RequestRejectedError
from src.db.repos.backup_databases import DatabaseSpec
from src.db.repos.backup_runs import RunRow
from src.db.repos.backup_targets import TargetRow
from src.domain import backup_policy as policy, backup_words as words
from src.domain.job_failure import JobFailedError
from src.schemas.curation.backup import BackupVerifyRequest, BackupVerifyResult
from src.services.backup import dump_restore, targets, verify
from src.services.backup.verify import SampleResult, Subject


FAKE = Path(__file__).with_name('fake_restic.py')
NOW = dt.datetime(2026, 12, 1, 3, 0, tzinfo=dt.UTC)
SPEC = DatabaseSpec('op_owner', 'UTF8', 'libc', 'en_US.utf8', 'en_US.utf8', None)
STORE = Path('/data/store')
COUNTS = {'photos': 5, 'claims': 9, 'events': 40, 'alembic_version': 1}


def _key(content: bytes, project: int = 3) -> str:
    sha = hashlib.sha256(content).hexdigest()
    return f'store/projects/{project}/originals/{sha[:2]}/{sha}'


class Repo:
    """A fake restic repository: a folder with a scenario the fake binary plays back."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / 'password').write_text('pw\n', encoding='utf-8')
        self.client = ResticClient(
            ResticRepo(str(root), root / 'password', root / 'cache'), binary=str(FAKE)
        )

    def play(self, scenario: dict[str, Any]) -> None:
        (self.root / 'scenario.json').write_text(json.dumps(scenario), encoding='utf-8')

    def calls(self) -> list[list[str]]:
        text = (self.root / 'calls.jsonl').read_text(encoding='utf-8')
        return [json.loads(line)['argv'] for line in text.splitlines()]


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def _target(**changes: Any) -> TargetRow:
    values: dict[str, Any] = {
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
    return TargetRow(**{**values, **changes})


def _run(manifest: dict[str, Any] | None = None, **changes: Any) -> RunRow:
    values: dict[str, Any] = {
        'run_key': 7,
        'run_id': uuid.uuid4(),
        'target_key': 1,
        'target_id': uuid.uuid4(),
        'job_id': None,
        'kind': 'backup',
        'status': 'succeeded',
        'started_at': dt.datetime(2026, 11, 30, 3, 0, tzinfo=dt.UTC),
        'finished_at': None,
        'db_snapshot': 'a1b2c3d4',
        'files_snapshots': ['f1f1f1f1', 'f2f2f2f2'],
        'schema_revision': '0034_library_backup',
        'manifest': {'row_counts': COUNTS, 'excluded_table_data': ['events']}
        if manifest is None
        else manifest,
        'bytes_added': 1,
        'error_code': None,
        'verified_at': None,
        'verify': None,
        'forgotten_at': None,
        'detail': None,
    }
    return RunRow(**{**values, **changes})


# ---- the repository check ----------------------------------------------------------------------------------


def test_the_check_reads_the_targets_rotating_group_and_passes(repo: Repo) -> None:
    repo.play({'check': {'stdout': [{'message_type': 'summary', 'num_errors': 0}]}})
    result = verify.check_repository(repo.client, (3, 28), NOW)
    assert result.passed
    assert result.read_subset == '3/28'
    assert result.finished_at == '2026-12-01T03:00:00Z'
    argv = next(a for a in repo.calls() if a[0] == 'check')
    assert argv[argv.index('--read-data-subset') + 1] == '3/28'
    assert result.message == words.check_passed('3/28')


def test_a_flipped_byte_in_the_repository_fails_the_check_with_its_reason(repo: Repo) -> None:
    errors = [
        {'message_type': 'error', 'error': {'message': 'pack 1f2e: ciphertext verification failed'}}
    ]
    repo.play(
        {
            'check': {
                'exit': 1,
                'stderr': errors,
                'stdout': [{'message_type': 'summary', 'num_errors': 1}],
            }
        }
    )
    result = verify.check_repository(repo.client, (2, 28), NOW)
    assert not result.passed
    assert result.error_code == 'verify_mismatch'
    assert result.message == words.CHECK_DAMAGED
    assert result.read_subset == '2/28'


def test_a_missing_repository_is_an_error_not_a_verdict_on_the_copy(repo: Repo) -> None:
    repo.play({'check': {'exit': 10, 'stderr': ['Fatal: repository does not exist']}})
    with pytest.raises(RepositoryMissingError):
        verify.check_repository(repo.client, (1, 28), NOW)


@pytest.mark.parametrize(
    ('next_group', 'groups', 'expected'),
    [(1, 28, (1, 28)), (28, 28, (28, 28)), (29, 28, (1, 28)), (5, 1, (1, 1)), (0, 4, (4, 4))],
)
def test_the_group_stays_inside_the_rotation(
    next_group: int, groups: int, expected: tuple[int, int]
) -> None:
    target = _target(check_next_group=next_group, check_groups=groups)
    assert verify.group_of(target) == expected


# ---- the counts ---------------------------------------------------------------------------------------------


def test_equal_counts_have_no_difference_and_the_dumps_left_out_table_is_not_compared() -> None:
    found = {**COUNTS, 'events': 0}
    checked, differing = verify.compare_counts(COUNTS, found, ['events'])
    assert differing == []
    assert checked == 3


def test_a_count_difference_names_the_table_with_both_numbers() -> None:
    found = {**COUNTS, 'claims': 8}
    _checked, differing = verify.compare_counts(COUNTS, found, ['events'])
    assert differing == [('claims', 8, 9)]
    sentence = words.counts_differ(differing)
    assert 'claims has 8, 9 recorded' in sentence


def test_a_table_the_copy_lacks_is_a_difference_even_when_it_was_empty() -> None:
    recorded = {'photos': 5, 'tags': 0}
    _checked, differing = verify.compare_counts(recorded, {'photos': 5}, [])
    assert differing == [('tags', None, 0)]
    assert 'tags is missing' in words.counts_differ(differing)


def test_a_table_only_a_newer_migration_made_is_not_looked_at() -> None:
    _checked, differing = verify.compare_counts({'photos': 5}, {'photos': 5, 'new_table': 3}, [])
    assert differing == []


# ---- the sample of originals --------------------------------------------------------------------------------


def _restored(tmp_path: Path, files: dict[str, bytes]) -> Path:
    root = tmp_path / 'restored'
    for key, content in files.items():
        path = root / str(verify.store_path(STORE, key)).lstrip('/')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def test_a_sample_that_matches_is_counted(tmp_path: Path) -> None:
    a, b = b'photo a', b'photo b'
    root = _restored(tmp_path, {_key(a): a, _key(b): b})
    got = verify.hash_sample(root, STORE, [(_key(a), None), (_key(b), None)], [])
    assert got == SampleResult(sampled=2, matched=2)
    assert got.clean


def test_a_hash_mismatch_names_the_key(tmp_path: Path) -> None:
    a = b'photo a'
    root = _restored(tmp_path, {_key(a): b'photo a with one byte flipped'})
    got = verify.hash_sample(root, STORE, [(_key(a), None)], [])
    assert got.changed == (_key(a),)
    assert not got.clean
    assert _key(a) in words.originals_differ(got.changed, got.missing)


def test_the_recorded_content_hash_wins_over_the_name_of_the_key(tmp_path: Path) -> None:
    content = b'photo c'
    key = _key(b'something else')  # a key whose name is not this content's hash
    root = _restored(tmp_path, {key: content})
    sha = hashlib.sha256(content).digest()
    assert verify.hash_sample(root, STORE, [(key, sha)], []).clean
    assert not verify.hash_sample(root, STORE, [(key, b'\x00' * 32)], []).clean


def test_a_sampled_file_the_copy_does_not_hold_is_named_missing(tmp_path: Path) -> None:
    a = b'photo a'
    got = verify.hash_sample(_restored(tmp_path, {}), STORE, [(_key(a), None)], [])
    assert got.missing == (_key(a),)
    assert 'not in the copy' in words.originals_differ(got.changed, got.missing)


def test_an_original_the_run_said_it_could_not_read_is_not_held_against_the_copy(
    tmp_path: Path,
) -> None:
    a = b'erased while the backup ran'
    erased = str(verify.store_path(STORE, _key(a)))
    got = verify.hash_sample(_restored(tmp_path, {}), STORE, [(_key(a), None)], [erased])
    assert got == SampleResult()


def test_the_samples_files_are_restored_from_both_file_snapshots_without_overwriting(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, Any]] = []

    class Client:
        def restore(self, snapshot: str, **kwargs: Any) -> None:
            calls.append((snapshot, kwargs['overwrite']))
            lines = kwargs['include_file'].read_text(encoding='utf-8').splitlines()
            assert lines == [str(verify.store_path(STORE, _key(b'a')))]

    destination = tmp_path / 'files'
    destination.mkdir()
    verify.restore_files(Client(), _run(), STORE, [(_key(b'a'), None)], destination)  # type: ignore[arg-type]
    assert calls == [('f1f1f1f1', 'never'), ('f2f2f2f2', 'never')]


def test_a_path_restic_would_read_as_a_pattern_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='pattern'):
        verify.restore_files(
            object(),  # type: ignore[arg-type]
            _run(),
            Path('/data/st*re'),
            [(_key(b'a'), None)],
            tmp_path,
        )


# ---- the restore test ---------------------------------------------------------------------------------------


class Scratch:
    """The seams of ``restore_test`` that touch a server, replaced; every call is recorded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.dropped: list[str] = []
        self.created: list[str] = []
        self.servers: list[dump_restore.Server] = []
        self.counts: dict[str, int] | Exception = dict(COUNTS)
        self.sample: SampleResult | Exception = SampleResult()
        monkeypatch.setattr(verify, '_drop_leftovers', lambda _server: None)
        monkeypatch.setattr(verify, '_restore_and_count', self._restore_and_count)
        monkeypatch.setattr(verify, '_sample_and_hash', self._sample_and_hash)
        monkeypatch.setattr(verify, '_drop', self._drop)

    def _restore_and_count(
        self, _subject: Subject, server: dump_restore.Server, database: str
    ) -> dict[str, int]:
        self.created.append(database)
        self.servers.append(server)
        if isinstance(self.counts, Exception):
            raise self.counts
        return self.counts

    def _sample_and_hash(self, *_args: Any) -> SampleResult:
        if isinstance(self.sample, Exception):
            raise self.sample
        return self.sample

    def _drop(self, _server: dump_restore.Server, database: str) -> None:
        self.dropped.append(database)


@pytest.fixture
def scratch(monkeypatch: pytest.MonkeyPatch) -> Scratch:
    return Scratch(monkeypatch)


def _subject(tmp_path: Path, **changes: Any) -> Subject:
    values: dict[str, Any] = {
        'client': object(),
        'run': _run(),
        'target': _target(),
        'spec': SPEC,
        'scratch': tmp_path,
        'store_dir': STORE,
        'bucket': False,
    }
    return Subject(**{**values, **changes})


@pytest.mark.asyncio
async def test_a_copy_that_restores_and_counts_equal_passes_and_the_scratch_database_is_gone(
    scratch: Scratch, tmp_path: Path
) -> None:
    result = await verify.restore_test(_subject(tmp_path), NOW)
    assert result.passed
    assert result.error_code is None
    assert result.tables_checked == 3
    assert 'every count matched' in result.message
    assert result.message.startswith('This copy was restored on a scratch server')
    assert scratch.dropped == scratch.created
    assert len(scratch.created) == 1


@pytest.mark.asyncio
async def test_the_scratch_database_is_never_the_live_one_nor_on_the_live_server(
    scratch: Scratch, tmp_path: Path
) -> None:
    await verify.restore_test(_subject(tmp_path), NOW)
    live = DatabaseSettings.from_env()
    database, server = scratch.created[0], scratch.servers[0]
    assert database.startswith(verify.SCRATCH_DB_PREFIX)
    assert database != live.name
    assert server.settings.direct_host == dump_restore.SCRATCH_HOST != live.direct_host


@pytest.mark.asyncio
async def test_a_count_difference_fails_with_the_table_named_and_the_database_is_dropped(
    scratch: Scratch, tmp_path: Path
) -> None:
    scratch.counts = {**COUNTS, 'photos': 4}
    result = await verify.restore_test(_subject(tmp_path), NOW)
    assert not result.passed
    assert result.error_code == 'verify_mismatch'
    assert 'photos has 4, 5 recorded' in result.message
    assert scratch.dropped == scratch.created


@pytest.mark.asyncio
async def test_a_truncated_dump_fails_with_its_served_reason(
    scratch: Scratch, tmp_path: Path
) -> None:
    scratch.counts = dump_restore.RestoreFailedError('pg_restore exited 1: unexpected end of file')
    result = await verify.restore_test(_subject(tmp_path), NOW)
    assert not result.passed
    assert result.error_code == 'verify_mismatch'
    assert 'could not be restored' in result.message
    assert 'unexpected end of file' not in result.message  # the page says it in plain words
    assert scratch.dropped == scratch.created


@pytest.mark.asyncio
async def test_a_dump_of_a_newer_schema_is_schema_too_new(scratch: Scratch, tmp_path: Path) -> None:
    scratch.counts = dump_restore.SchemaTooNewError('9999')
    result = await verify.restore_test(_subject(tmp_path), NOW)
    assert result.error_code == 'schema_too_new'
    assert 'newer version' in result.message
    assert scratch.dropped == scratch.created


@pytest.mark.asyncio
async def test_a_full_scratch_folder_is_not_enough_space(scratch: Scratch, tmp_path: Path) -> None:
    scratch.counts = dump_restore.NotEnoughSpaceError('too little')
    result = await verify.restore_test(_subject(tmp_path), NOW)
    assert result.error_code == 'not_enough_space'
    assert result.message == words.ERROR_WORDS['not_enough_space']


@pytest.mark.asyncio
async def test_a_dump_restic_cannot_read_fails_the_copy(scratch: Scratch, tmp_path: Path) -> None:
    from src.clients.restic import ResticFailedError

    scratch.counts = ResticFailedError('ciphertext verification failed', exit_code=1)
    result = await verify.restore_test(_subject(tmp_path), NOW)
    assert result.error_code == 'verify_mismatch'


@pytest.mark.asyncio
async def test_a_timeout_says_nothing_of_the_copy_but_the_scratch_database_is_still_dropped(
    scratch: Scratch, tmp_path: Path
) -> None:
    scratch.counts = ResticTimeoutError('restic dump ran too long')
    with pytest.raises(ResticTimeoutError):
        await verify.restore_test(_subject(tmp_path), NOW)
    assert scratch.dropped == scratch.created


@pytest.mark.asyncio
async def test_a_damaged_repository_found_while_reading_the_dump_fails_the_copy(
    scratch: Scratch, tmp_path: Path
) -> None:
    scratch.counts = RepositoryDamagedError('damaged')
    assert (await verify.restore_test(_subject(tmp_path), NOW)).error_code == 'verify_mismatch'


@pytest.mark.asyncio
async def test_a_hash_mismatch_fails_with_the_key_named(scratch: Scratch, tmp_path: Path) -> None:
    key = _key(b'photo a')
    scratch.sample = SampleResult(sampled=200, matched=199, changed=(key,))
    result = await verify.restore_test(
        _subject(tmp_path, target=_target(include_originals=True)), NOW
    )
    assert not result.passed
    assert key in result.message
    assert (result.originals_sampled, result.originals_matched) == (200, 199)
    assert scratch.dropped == scratch.created


@pytest.mark.asyncio
async def test_a_sample_that_matches_is_reported_in_numbers(
    scratch: Scratch, tmp_path: Path
) -> None:
    scratch.sample = SampleResult(sampled=200, matched=200)
    result = await verify.restore_test(
        _subject(tmp_path, target=_target(include_originals=True)), NOW
    )
    assert result.passed
    assert (result.originals_sampled, result.originals_matched) == (200, 200)
    assert '200 of 200 photos were read back' in result.message


@pytest.mark.asyncio
async def test_a_target_that_copies_no_photos_does_not_sample_any(
    scratch: Scratch, tmp_path: Path
) -> None:
    scratch.sample = RuntimeError('the sample must not be read')
    result = await verify.restore_test(_subject(tmp_path), NOW)
    assert result.passed
    assert result.originals_sampled == 0
    assert 'not copied by this place' in result.message


@pytest.mark.asyncio
async def test_a_bucket_stores_originals_are_asked_of_the_store_not_hashed(
    scratch: Scratch, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def present(_server: Any, _database: str) -> SampleResult:
        return SampleResult(
            sampled=3, matched=2, missing=('store/projects/3/originals/aa/' + 'a' * 64,)
        )

    monkeypatch.setattr(verify, 'originals_presence', present)
    result = await verify.restore_test(_subject(tmp_path, bucket=True), NOW)
    assert not result.passed
    assert 'not in the copy' in result.message


@pytest.mark.asyncio
async def test_a_copy_with_no_record_of_its_counts_is_not_restored_at_all(
    scratch: Scratch, tmp_path: Path
) -> None:
    result = await verify.restore_test(_subject(tmp_path, run=_run(manifest={'x': 1})), NOW)
    assert result.error_code == 'verify_mismatch'
    assert result.message == words.NO_MANIFEST
    assert scratch.created == []


def test_the_refusal_words_exist_for_the_codes_a_verify_raises() -> None:
    assert words.ERROR_WORDS['verify_mismatch']
    assert words.ERROR_WORDS['not_enough_space']


# ---- the route's service ------------------------------------------------------------------------------------


class _Started:
    def __init__(self) -> None:
        self.job = type('Job', (), {'id': uuid.uuid4()})()


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_: object) -> None:
        return None


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {'params': None, 'target': _target(), 'run': _run()}

    async def get_by_id(_session: Any, _wire: uuid.UUID) -> TargetRow | None:
        return seen['target']

    async def run_by_id(_session: Any, _key: int, _wire: uuid.UUID) -> RunRow | None:
        return seen['run']

    async def start_job(_session: Any, kind: str, project: Any, *, params: Any, requested_by: str):
        seen.update(kind=kind, project=project, params=dict(params), by=requested_by)
        return _Started()

    monkeypatch.setattr(verify, 'deployment_tx', lambda _s, _r: _Tx())
    monkeypatch.setattr(verify.targets_repo, 'get_by_id', get_by_id)
    monkeypatch.setattr(verify.runs_repo, 'run_by_id', run_by_id)
    monkeypatch.setattr(verify, 'start_job', start_job)
    return seen


@pytest.mark.asyncio
async def test_a_verify_request_without_a_run_checks_the_newest_by_restoring(
    route: dict[str, Any],
) -> None:
    ref = await verify.start_verify(object(), str(route['target'].target_id), BackupVerifyRequest())  # type: ignore[arg-type]
    assert route['kind'] == 'backup_verify'
    assert route['project'] is None  # deployment-wide
    assert route['params'] == {'target_id': str(route['target'].target_id), 'mode': 'restore'}
    assert ref.kind == 'backup_verify'


@pytest.mark.asyncio
async def test_a_check_request_enqueues_the_job_in_check_mode(route: dict[str, Any]) -> None:
    await verify.start_verify(
        object(),  # type: ignore[arg-type]
        str(route['target'].target_id),
        BackupVerifyRequest(mode='check'),
    )
    assert route['params'] == {'target_id': str(route['target'].target_id), 'mode': 'check'}


@pytest.mark.asyncio
async def test_a_verify_request_names_the_backup_it_checks(route: dict[str, Any]) -> None:
    run = route['run']
    await verify.start_verify(
        object(),  # type: ignore[arg-type]
        str(route['target'].target_id),
        BackupVerifyRequest(run_id=str(run.run_id)),
    )
    assert route['params']['run_id'] == str(run.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'case', ['bad_target_id', 'no_target', 'bad_run_id', 'no_run', 'not_a_backup']
)
async def test_a_verify_request_for_something_that_is_not_there_is_a_404_and_starts_no_job(
    route: dict[str, Any], case: str
) -> None:
    target_id, run_id = str(route['target'].target_id), str(uuid.uuid4())
    if case == 'bad_target_id':
        target_id = 'not-a-uuid'
    elif case == 'no_target':
        route['target'] = None
    elif case == 'bad_run_id':
        run_id = 'not-a-uuid'
    elif case == 'no_run':
        route['run'] = None
    else:
        route['run'] = _run(kind='verify')
    with pytest.raises(RequestRejectedError) as caught:
        await verify.start_verify(object(), target_id, BackupVerifyRequest(run_id=run_id))  # type: ignore[arg-type]
    assert caught.value.status_code == 404
    assert route['params'] is None


@pytest.mark.asyncio
@pytest.mark.parametrize('raw', ['not-a-uuid', '5b1f1d2e-7c0a-4c55-9a43-2f6f1f0a8c11'])
async def test_the_one_target_lookup_refuses_an_unknown_place_with_a_404(
    route: dict[str, Any], raw: str
) -> None:
    route['target'] = None
    with pytest.raises(RequestRejectedError) as caught:
        await targets.target_or_404(object(), raw)  # type: ignore[arg-type]
    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_the_one_target_lookup_returns_the_row(route: dict[str, Any]) -> None:
    found = await targets.target_or_404(object(), str(route['target'].target_id))  # type: ignore[arg-type]
    assert found is route['target']


# ---- the job: what the schedule starts, and what a person's request adds -------------------------------------


class Recorder:
    """The database and repository seams of ``run_verify_job``, replaced; every write is recorded in order."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.target = _target()
        self.run = _run()
        self.verified_at: dt.datetime | None = None
        self.check: BackupVerifyResult | Exception = BackupVerifyResult(
            passed=True, read_subset='1/28'
        )
        self.restore: BackupVerifyResult | Exception = BackupVerifyResult(
            passed=True, message='restored'
        )
        self.log: list[tuple[str, Any]] = []
        monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))
        monkeypatch.setattr(verify.targets_repo, 'get_by_id', self._target_by_id)
        monkeypatch.setattr(verify.runs_repo, 'points_page', self._points)
        monkeypatch.setattr(verify.runs_repo, 'run_by_id', self._run_by_id)
        monkeypatch.setattr(verify.runs_repo, 'last_verified', self._last_verified)
        for name in (
            'fail_stale_verifies',
            'insert_verify_running',
            'finish_verify',
            'record_check',
            'record_restore_test',
            'advance_check_group',
        ):
            monkeypatch.setattr(verify.runs_repo, name, self._write(name))
        monkeypatch.setattr(verify.targets, 'restic_client_for', lambda _t: object())
        monkeypatch.setattr(verify, 'check_repository', self._check)
        monkeypatch.setattr(verify, 'restore_test', self._restore)
        monkeypatch.setattr(verify, '_live_spec', lambda: SPEC)

    async def _target_by_id(self, _session: Any, _wire: uuid.UUID) -> TargetRow:
        return self.target

    async def _points(self, *_args: Any) -> list[RunRow]:
        return [self.run]

    async def _run_by_id(self, *_args: Any) -> RunRow:
        return self.run

    async def _last_verified(self, _session: Any) -> dict[int, RunRow]:
        if self.verified_at is None:
            return {}
        return {self.target.target_key: _run(verified_at=self.verified_at)}

    def _write(self, name: str) -> Any:
        async def write(_session: Any, *args: Any, **kwargs: Any) -> int:
            self.log.append((name, (args, kwargs)))
            return 0

        return write

    def _check(self, _client: Any, group: tuple[int, int], _now: dt.datetime) -> BackupVerifyResult:
        self.log.append(('check', group))
        if isinstance(self.check, Exception):
            raise self.check
        return self.check

    async def _restore(self, _subject: Any, _now: dt.datetime) -> BackupVerifyResult:
        self.log.append(('restore', None))
        if isinstance(self.restore, Exception):
            raise self.restore
        return self.restore

    def names(self) -> list[str]:
        return [name for name, _ in self.log]

    def written(self, name: str) -> tuple[Any, dict[str, Any]]:
        return next(args for n, args in self.log if n == name)


class FakeCtx:
    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.job_id = uuid.uuid4()

    def session(self) -> Any:
        return _Tx2()


class _Tx2:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_: object) -> None:
        return None


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Recorder:
    return Recorder(monkeypatch, tmp_path)


def _scheduled(rec: Recorder, **extra: Any) -> FakeCtx:
    """The two parameters the schedule starts the job with."""
    return FakeCtx({'target_id': str(rec.target.target_id), 'run_id': str(rec.run.run_id), **extra})


@pytest.mark.asyncio
async def test_the_scheduled_start_reads_a_share_and_restores_when_no_restore_test_is_on_record(
    job: Recorder,
) -> None:
    answer = await verify.run_verify_job(_scheduled(job))  # type: ignore[arg-type]
    assert job.names() == [
        'fail_stale_verifies',
        'insert_verify_running',
        'check',
        'record_check',
        'advance_check_group',
        'restore',
        'finish_verify',
        'record_restore_test',
    ]
    assert answer['restored'] is True
    _args, kwargs = job.written('record_restore_test')
    assert kwargs == {'passed': True}
    document = job.written('record_restore_test')[0][1]
    assert document['read_subset'] == '1/28'  # the share the check read stays on the run


@pytest.mark.asyncio
async def test_the_scheduled_start_only_reads_a_share_while_the_last_restore_test_is_recent(
    job: Recorder,
) -> None:
    job.verified_at = dt.datetime.now(dt.UTC) - dt.timedelta(days=2)
    answer = await verify.run_verify_job(_scheduled(job))  # type: ignore[arg-type]
    assert 'restore' not in job.names()
    assert 'record_restore_test' not in job.names()
    assert 'advance_check_group' in job.names()
    assert answer['restored'] is False


@pytest.mark.asyncio
async def test_the_scheduled_start_restores_again_once_the_restore_test_is_older_than_the_interval(
    job: Recorder,
) -> None:
    job.verified_at = dt.datetime.now(dt.UTC) - dt.timedelta(days=job.target.verify_every_days + 1)
    await verify.run_verify_job(_scheduled(job))  # type: ignore[arg-type]
    assert 'restore' in job.names()


@pytest.mark.asyncio
async def test_a_check_that_finds_damage_stops_before_the_restore_and_keeps_its_share(
    job: Recorder,
) -> None:
    job.check = BackupVerifyResult(
        passed=False, error_code='verify_mismatch', message=words.CHECK_DAMAGED, read_subset='1/28'
    )
    with pytest.raises(JobFailedError) as caught:
        await verify.run_verify_job(_scheduled(job))  # type: ignore[arg-type]
    assert caught.value.code == 'verify_mismatch'
    assert 'restore' not in job.names()
    assert 'advance_check_group' not in job.names()
    assert 'record_restore_test' not in job.names()
    assert job.written('finish_verify')[1]['status'] == 'failed'


@pytest.mark.asyncio
async def test_a_persons_request_restores_without_reading_a_share(job: Recorder) -> None:
    job.verified_at = dt.datetime.now(dt.UTC)  # a restore test just passed; the person asks anyway
    await verify.run_verify_job(_scheduled(job, mode='restore'))  # type: ignore[arg-type]
    assert 'check' not in job.names()
    assert 'restore' in job.names()


@pytest.mark.asyncio
async def test_a_persons_check_reads_a_share_and_restores_nothing(job: Recorder) -> None:
    job.verified_at = None  # a restore test is due; a check does not do it
    answer = await verify.run_verify_job(_scheduled(job, mode='check'))  # type: ignore[arg-type]
    assert job.names() == [
        'fail_stale_verifies',
        'insert_verify_running',
        'check',
        'record_check',
        'advance_check_group',
        'finish_verify',
    ]
    assert answer['passed'] is True
    assert answer['restored'] is False
    assert job.written('finish_verify')[1]['status'] == 'succeeded'


@pytest.mark.asyncio
async def test_a_persons_check_that_reads_damage_leaves_the_run_not_verified(
    job: Recorder,
) -> None:
    job.check = BackupVerifyResult(
        passed=False, error_code='verify_mismatch', message=words.CHECK_DAMAGED, read_subset='1/28'
    )
    with pytest.raises(JobFailedError) as caught:
        await verify.run_verify_job(_scheduled(job, mode='check'))  # type: ignore[arg-type]
    assert caught.value.code == 'verify_mismatch'
    assert job.names() == [
        'fail_stale_verifies',
        'insert_verify_running',
        'check',
        'record_check',
        'finish_verify',
    ]
    finished = job.written('finish_verify')
    assert finished[1]['status'] == 'failed'
    assert finished[1]['error_code'] == 'verify_mismatch'
    assert finished[1]['verify']['passed'] is False


@pytest.mark.asyncio
async def test_a_failed_restore_test_clears_the_good_mark_and_fails_the_job(job: Recorder) -> None:
    job.restore = BackupVerifyResult(passed=False, error_code='verify_mismatch', message='counts')
    with pytest.raises(JobFailedError):
        await verify.run_verify_job(_scheduled(job))  # type: ignore[arg-type]
    assert job.written('record_restore_test')[1] == {'passed': False}


@pytest.mark.asyncio
async def test_a_repository_that_cannot_be_opened_says_nothing_of_the_copy(job: Recorder) -> None:
    job.check = RepositoryLockedError('locked')
    with pytest.raises(JobFailedError) as caught:
        await verify.run_verify_job(_scheduled(job))  # type: ignore[arg-type]
    assert caught.value.code == 'repository_locked'
    assert 'record_check' not in job.names()
    assert 'record_restore_test' not in job.names()
    assert job.written('finish_verify')[1]['status'] == 'failed'


@pytest.mark.asyncio
async def test_without_a_run_the_newest_backup_is_checked(job: Recorder) -> None:
    ctx = FakeCtx({'target_id': str(job.target.target_id)})
    await verify.run_verify_job(ctx)  # type: ignore[arg-type]
    assert job.written('record_check')[0][0] == job.run.run_id


@pytest.mark.asyncio
async def test_an_unknown_way_to_check_is_refused_before_anything_is_written(job: Recorder) -> None:
    with pytest.raises(JobFailedError):
        await verify.run_verify_job(_scheduled(job, mode='whenever'))  # type: ignore[arg-type]
    assert job.log == []


def test_a_restore_test_is_due_when_none_is_on_record_or_the_last_is_old_enough() -> None:
    assert policy.restore_check_is_due(7, None, NOW)
    assert policy.restore_check_is_due(7, NOW - dt.timedelta(days=7), NOW)
    assert not policy.restore_check_is_due(7, NOW - dt.timedelta(days=6), NOW)


@pytest.mark.parametrize(
    ('mode', 'due', 'expected'),
    [
        ('auto', True, (True, True)),
        ('auto', False, (True, False)),
        ('check', True, (True, False)),
        ('restore', False, (False, True)),
    ],
)
def test_the_steps_each_way_of_starting_the_job_takes(
    mode: str, due: bool, expected: tuple[bool, bool]
) -> None:
    assert verify.steps_of(mode, due=due) == expected
