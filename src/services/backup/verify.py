"""Check that a backup works: read part of the repository, and restore the newest copy and count it (chapter 11).

"Last good backup" means a copy that was restored and counted, not a file that exists. The job ``backup_verify`` takes
``target_id`` and optionally ``run_id`` (the newest backup by default) and does two things:

* Reads the target's next share of the repository: ``restic check --read-data-subset=n/t``, the target's rotating
  group, so all the repository's data is read once every ``check_groups`` runs (restic "Checking integrity": ``n/t``
  checks one part of the pack files at a time). It reads data; it does not make a run good.
* Restores the copy when a restore test is due (every ``verify_every_days``), or when a person asks for one: the run's
  dump is written out of the repository, restored into the scratch server ``backup-verify-db`` as a database made
  for it, migrated, and counted against the run's manifest (``dump_restore``); a sample of uploaded originals is
  restored from the run's file snapshots and hashed, or, for a bucket store, every original's presence is asked of
  the store. The scratch database and the scratch files are removed at the end, on a failure too. A pass sets
  ``verified_at``.

The schedule starts the job with those two parameters; a person's request adds ``mode: restore``. A check that found
damage stops the job before the restore. The functions that decide (compare counts, hash a sample, name a result) are
pure; the job supplies the database, the repository and the store. The live database is never opened for writing: only
its collation is read.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, TypeGuard

import psycopg

from src.clients.photo_path import get_photo_path_client
from src.clients.restic import (
    RepositoryDamagedError,
    RepositoryLockedError,
    RepositoryMissingError,
    ResticError,
    ResticFailedError,
    ResticTimeoutError,
    WrongPasswordError,
)
from src.clients.storage.scratch import ScratchFolder
from src.config.database import CONNECT_TIMEOUT_S, DatabaseSettings
from src.config.storage import store_is_bucket, store_local_dir
from src.core.logging import get_logger
from src.db.repos import (
    backup_databases as databases,
    backup_runs as runs_repo,
    backup_targets as targets_repo,
)
from src.db.session import deployment_tx
from src.domain import backup_policy as policy, backup_words as words
from src.domain.job_failure import JobFailedError
from src.schemas.curation.backup import BackupVerifyRequest, BackupVerifyResult
from src.schemas.curation.config_common import JobRefWire
from src.services.backup import dump_restore, targets
from src.services.jobs.service import start_job
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path_errors import PhotoPathError
    from src.clients.restic import ResticClient
    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

MODE_CHECK: Final = 'check'
MODE_RESTORE: Final = 'restore'
MODE_AUTO: Final = 'auto'
MODES: Final = (MODE_AUTO, MODE_CHECK, MODE_RESTORE)
JOB_KIND: Final = 'backup_verify'
JOB_LABEL: Final = 'Check'
_REASON: Final = 'backup targets and runs: deployment-wide tables, read whole'
CHECK_TIMEOUT_S: Final = 6 * 3600.0
UNLOCK_TIMEOUT_S: Final = 300.0
FILES_TIMEOUT_S: Final = 3600.0
SCRATCH_DB_PREFIX: Final = 'openprocessor_verify_'
BUCKET_PAGE: Final = 500
type Presence = Callable[[int, Sequence[str]], Awaitable[Sequence[bool | PhotoPathError]]]
"""Whether each original key of one project is in the store, in input order."""
HASH_CHUNK: Final = 1 << 20
_PLAIN_PATH: Final = re.compile(r'[A-Za-z0-9_./-]+')
"""A path restic reads as a pattern literally: none of its glob characters."""
_PROJECT_OF_KEY: Final = re.compile(r'store/projects/(\d+)/originals/')


def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def failure(code: str, message: str, now: dt.datetime, **fields: Any) -> BackupVerifyResult:
    """A verify that found a problem with the copy itself."""
    return BackupVerifyResult(
        passed=False,
        error_code=code,  # the served code, checked by the model
        message=message,
        finished_at=_iso(now),
        **fields,
    )


# --- the repository check ---------------------------------------------------------------------------


def group_of(target: TargetRow) -> tuple[int, int]:
    """The ``(n, t)`` group the target's next check reads: ``n`` is kept inside ``1..t``."""
    total = max(target.check_groups, 1)
    return ((target.check_next_group - 1) % total) + 1, total


def check_repository(
    client: ResticClient, group: tuple[int, int], now: dt.datetime
) -> BackupVerifyResult:
    """Read group ``group`` of the repository's data.

    Raises:
        ResticError: the repository could not be opened (missing, locked, wrong password, timed out).

    Locks a killed worker left are removed first (:meth:`ResticClient.unlock`: stale ones only).
    """
    subset = f'{group[0]}/{group[1]}'
    client.unlock(timeout_s=UNLOCK_TIMEOUT_S)
    try:
        client.check(timeout_s=CHECK_TIMEOUT_S, read_data_subset=group)
    except RepositoryDamagedError:
        return failure('verify_mismatch', words.CHECK_DAMAGED, now, read_subset=subset)
    return BackupVerifyResult(
        passed=True, message=words.check_passed(subset), finished_at=_iso(now), read_subset=subset
    )


# --- the counts -----------------------------------------------------------------------------------


def compare_counts(
    recorded: Mapping[str, int], found: Mapping[str, int], excluded: Sequence[str]
) -> tuple[int, list[tuple[str, int | None, int]]]:
    """The tables whose restored count is not the recorded one, and how many tables were compared.

    Tables whose data a dump leaves out (``excluded``) are not compared. A table the migrations added after the
    dump was made is in ``found`` only and is not looked at; a recorded table that is gone is a difference.
    """
    checked = 0
    differing: list[tuple[str, int | None, int]] = []
    for table, expected in sorted(recorded.items()):
        if table in excluded:
            continue
        checked += 1
        got = found.get(table)
        if got != expected:
            differing.append((table, got, expected))
    return checked, differing


# --- the sample of originals ----------------------------------------------------------------------


@dataclass(frozen=True)
class SampleResult:
    sampled: int = 0
    matched: int = 0
    changed: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.changed and not self.missing


def expected_sha256(key: str, content_sha256: bytes | None) -> str:
    """What an original's bytes must hash to: its recorded content hash, else the hash its key is named for."""
    return content_sha256.hex() if content_sha256 else key.rsplit('/', 1)[-1]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def store_path(store_dir: Path, key: str) -> Path:
    """The file an original's storage key names inside the store folder (``store/`` is the store's own name)."""
    return store_dir / key.removeprefix('store/')


def hash_sample(
    restored_root: Path,
    store_dir: Path,
    sample: Sequence[tuple[str, bytes | None]],
    unreadable: Sequence[str],
) -> SampleResult:
    """Hash the sample's files in ``restored_root`` (a restic restore of absolute paths) against what each must be.

    An original the run could not read because it was erased while it ran (``unreadable``, the manifest's own list)
    is not part of the sample: the run already said it is not in the copy.
    """
    skipped = set(unreadable)
    sampled = matched = 0
    changed: list[str] = []
    missing: list[str] = []
    for key, content in sample:
        original = store_path(store_dir, key)
        if str(original) in skipped:
            continue
        sampled += 1
        restored = restored_root / str(original).lstrip('/')
        if not restored.is_file():
            missing.append(key)
        elif sha256_of(restored) == expected_sha256(key, content):
            matched += 1
        else:
            changed.append(key)
    return SampleResult(sampled, matched, tuple(changed), tuple(missing))


def restore_paths(
    client: ResticClient,
    snapshots: Sequence[str],
    paths: Sequence[str],
    *,
    target: Path,
    list_file: Path,
    timeout_s: float,
) -> None:
    """Restore the listed absolute ``paths`` (files or folders) from ``snapshots`` into ``target``, never overwriting.

    Every snapshot is read in order with ``--overwrite never``, so a path held by several comes from the first that
    holds it and a file already in ``target`` is never written (restic, "Restoring from a snapshot").

    Raises:
        ValueError: a path holds a character restic reads as a pattern.
    """
    if not all(_PLAIN_PATH.fullmatch(path) for path in paths):
        raise ValueError('a path to restore holds a character restic would read as a pattern')
    list_file.write_text('\n'.join(paths) + '\n', encoding='utf-8')
    for snapshot in snapshots:
        client.restore(
            snapshot,
            target=target,
            overwrite='never',
            include_file=list_file,
            timeout_s=timeout_s,
        )


def restore_files(
    client: ResticClient,
    run: RunRow,
    store_dir: Path,
    sample: Sequence[tuple[str, bytes | None]],
    destination: Path,
) -> None:
    """Restore the sample's files from the run's file snapshots into ``destination``.

    The files of one run are in two snapshots (the pass before the dump and the pass after it): a file uploaded in
    between is only in the second, one erased in between only in the first, so both are read, the first winning.

    Raises:
        ValueError: a path holds a character restic reads as a pattern.
    """
    restore_paths(
        client,
        run.files_snapshots,
        [str(store_path(store_dir, key)) for key, _ in sample],
        target=destination,
        list_file=destination.parent / 'sample.list',
        timeout_s=FILES_TIMEOUT_S,
    )


# --- the restore test -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Subject:
    """What a restore test is given."""

    client: ResticClient
    run: RunRow
    target: TargetRow
    spec: databases.DatabaseSpec
    scratch: Path
    store_dir: Path | None
    bucket: bool


def _live_spec() -> databases.DatabaseSpec:
    """The live database's owner, encoding and collation: the scratch database is made the same."""
    live = DatabaseSettings.from_env()
    conninfo = psycopg.conninfo.make_conninfo(
        host=live.direct_host,
        port=live.port,
        dbname=live.name,
        user=live.user('app'),
        password=live.password('app'),
        sslmode=live.sslmode,
        application_name=dump_restore.APPLICATION_NAME,
        connect_timeout=CONNECT_TIMEOUT_S,
    )
    with psycopg.connect(conninfo, autocommit=True) as conn:
        spec = databases.read_spec(conn, live.name)
    if spec is None:
        raise RuntimeError(f'the live database {live.name!r} is not on its server')
    return spec


def _restore_and_count(
    subject: Subject, server: dump_restore.Server, database: str
) -> dict[str, int]:
    dump = dump_restore.dump_to_scratch(subject.client, subject.run, subject.scratch)
    revision = subject.run.schema_revision or (subject.run.manifest or {}).get('schema_revision')
    dump_restore.restore_into(server, database, dump, subject.spec, schema_revision=revision)
    dump.unlink(missing_ok=True)
    return dump_restore.count_tables(server, database)


def _sample_and_hash(
    subject: Subject, store_dir: Path, server: dump_restore.Server, database: str
) -> SampleResult:
    """Restore a sample of uploaded originals from the run's file snapshots and hash them (local store)."""
    with dump_restore.open_database(server, database) as conn:
        sample = databases.sample_originals(conn, str(subject.run.run_id), policy.VERIFY_SAMPLE)
    if not sample:
        return SampleResult()
    destination = subject.scratch / 'files'
    destination.mkdir()
    restore_files(subject.client, subject.run, store_dir, sample, destination)
    unreadable = (subject.run.manifest or {}).get('unreadable') or []
    return hash_sample(destination, store_dir, sample, unreadable)


async def originals_presence(
    server: dump_restore.Server, database: str, present: Presence | None = None
) -> SampleResult:
    """Ask the store whether every original ``database`` names is there (local folder or bucket alike): a bucket
    store's verify, and the restore's look for the originals it must put back.

    ``present`` answers for the keys of one project; the default asks the front (``originals_present``). The
    restore passes the store itself: its offline form has stopped the front."""
    ask = present or get_photo_path_client().originals_present
    stack = contextlib.ExitStack()
    conn = await asyncio.to_thread(
        stack.enter_context, dump_restore.open_database(server, database)
    )
    sampled = matched = 0
    missing: list[str] = []
    after = ''
    try:
        while keys := await asyncio.to_thread(databases.originals_after, conn, after, BUCKET_PAGE):
            after = keys[-1]
            by_project: dict[int, list[str]] = {}
            for key in keys:
                found = _PROJECT_OF_KEY.match(key)
                if found:
                    by_project.setdefault(int(found.group(1)), []).append(key)
            for project_key, group in by_project.items():
                answers = await ask(project_key, group)
                for key, answer in zip(group, answers, strict=True):
                    sampled += 1
                    if answer is True:
                        matched += 1
                    else:
                        missing.append(key)
    finally:
        await asyncio.to_thread(stack.close)
    return SampleResult(sampled, matched, (), tuple(missing))


def _drop(server: dump_restore.Server, database: str) -> None:
    """Drop the scratch database, whatever state it is in; a failure is logged, never raised over a result."""
    try:
        with dump_restore.open_maintenance(server) as conn:
            databases.drop_database(conn, database)
    except psycopg.Error as exc:
        logger.warning('verify_scratch_not_dropped', database=database, error=type(exc).__name__)


def _drop_leftovers(server: dump_restore.Server) -> None:
    """Drop the scratch databases a verify that was killed left behind."""
    with dump_restore.open_maintenance(server) as conn:
        for name in databases.list_databases(conn, SCRATCH_DB_PREFIX):
            databases.drop_database(conn, name)


def _refusal(exc: Exception, when: str, now: dt.datetime) -> BackupVerifyResult | None:
    """The result a refusal or a finding of the copy becomes, or ``None`` for an error that says nothing of it."""
    if isinstance(exc, dump_restore.NotEnoughSpaceError):
        return failure('not_enough_space', words.ERROR_WORDS['not_enough_space'], now)
    if isinstance(exc, dump_restore.SchemaTooNewError):
        return failure('schema_too_new', words.too_new(when), now)
    if isinstance(exc, dump_restore.RestoreFailedError | RepositoryDamagedError):
        return failure('verify_mismatch', words.not_restorable(when), now)
    if isinstance(exc, ResticFailedError) and not isinstance(exc, ResticTimeoutError):
        return failure('verify_mismatch', words.not_restorable(when), now)
    return None


async def restore_test(subject: Subject, now: dt.datetime) -> BackupVerifyResult:
    """Restore the run's copy on the scratch server, count it, and check its originals.

    The scratch database and files are removed at the end, on a failure too.

    Raises:
        ResticError: the repository could not be opened, or a call timed out (nothing is said of the copy).
    """
    manifest = subject.run.manifest or {}
    recorded = manifest.get('row_counts')
    if not isinstance(recorded, dict):
        return failure('verify_mismatch', words.NO_MANIFEST, now)
    when = words.moment_words(subject.run.started_at, subject.target.time_zone)
    server = dump_restore.scratch_server(subject.scratch)
    database = f'{SCRATCH_DB_PREFIX}{uuid.uuid4().hex[:12]}'
    try:
        await asyncio.to_thread(_drop_leftovers, server)
        found = await asyncio.to_thread(_restore_and_count, subject, server, database)
        checked, differing = compare_counts(
            recorded, found, manifest.get('excluded_table_data', [])
        )
        if differing:
            return failure(
                'verify_mismatch', words.counts_differ(differing), now, tables_checked=checked
            )
        if subject.bucket:
            sample = await originals_presence(server, database)
        elif subject.target.include_originals and subject.store_dir is not None:
            sample = await asyncio.to_thread(
                _sample_and_hash, subject, subject.store_dir, server, database
            )
        else:
            sample = SampleResult()
        fields = {
            'tables_checked': checked,
            'originals_sampled': sample.sampled,
            'originals_matched': sample.matched,
        }
        if not sample.clean:
            return failure(
                'verify_mismatch',
                words.originals_differ(sample.changed, sample.missing),
                now,
                **fields,
            )
        message = words.verify_passed(
            when,
            tables=checked,
            sampled=sample.sampled,
            matched=sample.matched,
            present_only=subject.bucket,
            copied=subject.target.include_originals or subject.bucket,
        )
        return BackupVerifyResult(passed=True, message=message, finished_at=_iso(now), **fields)
    except (dump_restore.DumpRestoreError, ResticError) as exc:
        refused = _refusal(exc, when, now)
        if refused is None:
            raise
        logger.warning('verify_copy_refused', code=refused.error_code, error=type(exc).__name__)
        return refused
    finally:
        await asyncio.to_thread(_drop, server, database)


# --- the job --------------------------------------------------------------------------------------


def _infrastructure_code(exc: ResticError) -> str | None:
    """The served code of a restic error that says nothing about the copy (the repository could not be used)."""
    if isinstance(exc, RepositoryMissingError):
        return 'target_missing'
    if isinstance(exc, WrongPasswordError):
        return 'wrong_password'
    if isinstance(exc, RepositoryLockedError):
        return 'repository_locked'
    return None


def _holds_a_copy(run: RunRow | None) -> TypeGuard[RunRow]:
    """Whether ``run`` is a backup that made a database copy (the only run a restore test can restore)."""
    return run is not None and run.kind == 'backup' and run.db_snapshot is not None


async def _chosen_run(ctx: JobContext, target: TargetRow) -> RunRow:
    """The restore point the job's parameters name, or the target's newest one."""
    raw = ctx.params.get('run_id')
    async with ctx.session() as session:
        if raw:
            try:
                wire_id = uuid.UUID(str(raw))
            except ValueError:
                raise JobFailedError('not_found', f'There is no backup {raw}.') from None
            run = await runs_repo.run_by_id(session, target.target_key, wire_id)
            if not _holds_a_copy(run):
                raise JobFailedError('not_found', f'There is no backup {raw} of this place.')
            return run
        newest = await runs_repo.points_page(session, target.target_key, runs_repo.FIRST_AFTER, 1)
    if not newest:
        raise JobFailedError('no_restore_point', words.NO_RESTORE_POINT)
    return newest[0]


def steps_of(mode: str, *, due: bool) -> tuple[bool, bool]:
    """Whether the job reads the repository, and whether it restores the copy.

    ``auto`` (what the schedule starts) always reads the target's next group and restores when a restore test is
    due; ``check`` and ``restore`` do one of the two whatever the date (``restore`` is a person's request).
    """
    if mode == MODE_CHECK:
        return True, False
    if mode == MODE_RESTORE:
        return False, True
    return True, due


async def _last_verified_at(ctx: JobContext, target: TargetRow) -> dt.datetime | None:
    async with ctx.session() as session:
        newest = (await runs_repo.last_verified(session)).get(target.target_key)
    return None if newest is None else newest.verified_at


async def run_verify_job(ctx: JobContext) -> dict[str, Any]:
    """``backup_verify``: read the target's next share of the repository and restore the copy when a restore test
    is due. The params are ``target_id`` and optionally ``run_id`` (the newest backup by default); ``mode`` is
    ``auto`` unless a person's request says ``restore`` (always restore) or a caller says ``check``."""
    mode = str(ctx.params.get('mode') or MODE_AUTO)
    if mode not in MODES:
        raise JobFailedError('invalid_request', f'Unknown way to check a backup: {mode!r}.')
    wire_id = str(ctx.params.get('target_id') or '')
    verify_id = uuid.uuid4()
    async with ctx.session() as session:
        target = await targets_repo.get_by_id(session, uuid.UUID(wire_id))
        if target is None:
            raise JobFailedError('not_found', f'There is no backup place {wire_id}.')
    run = await _chosen_run(ctx, target)
    now = dt.datetime.now(dt.UTC)
    do_check, do_restore = steps_of(
        mode,
        due=policy.restore_check_is_due(
            target.verify_every_days, await _last_verified_at(ctx, target), now
        ),
    )
    async with ctx.session() as session:
        await runs_repo.fail_stale_verifies(session, target.target_key)
        await runs_repo.insert_verify_running(session, verify_id, target.target_key, ctx.job_id)
    client = targets.restic_client_for(target)
    result: BackupVerifyResult | None = None
    restored = False
    try:
        if do_check:
            result = await asyncio.to_thread(check_repository, client, group_of(target), now)
            await _record_check(ctx, run, target, result)
        if do_restore and (result is None or result.passed):
            subset = result.read_subset if result else (run.verify or {}).get('read_subset')
            with ScratchFolder(str(ctx.job_id)) as scratch:
                subject = Subject(
                    client=client,
                    run=run,
                    target=target,
                    spec=await asyncio.to_thread(_live_spec),
                    scratch=scratch.path,
                    store_dir=store_local_dir(),
                    bucket=store_is_bucket(),
                )
                result = (await restore_test(subject, now)).model_copy(
                    update={'read_subset': subset}
                )
            restored = True
    except ResticError as exc:
        code = _infrastructure_code(exc)
        message = words.ERROR_WORDS.get(code or '', words.INTERRUPTED)
        await _finish(ctx, verify_id, run, _interrupted(code, message), restored=False)
        raise JobFailedError(code or 'verify_interrupted', message) from exc
    if result is None:
        raise JobFailedError('invalid_request', 'Nothing was asked of the check.')
    await _finish(ctx, verify_id, run, result, restored=restored)
    if not result.passed:
        raise JobFailedError(result.error_code or 'verify_mismatch', result.message)
    return {
        'run_id': str(run.run_id),
        'passed': True,
        'restored': restored,
        'message': result.message,
    }


def _interrupted(code: str | None, message: str) -> BackupVerifyResult:
    """What a verify that could not use the repository says: nothing of the copy, only why it stopped."""
    return BackupVerifyResult(
        passed=False, error_code=code, message=message, finished_at=_iso(dt.datetime.now(dt.UTC))
    )


async def _record_check(
    ctx: JobContext, run: RunRow, target: TargetRow, result: BackupVerifyResult
) -> None:
    """Write a repository check's result on the backup it followed and, when it found nothing, move to the next
    share. A check that found damage keeps its share, so the damage is read again and stays visible."""
    async with ctx.session() as session:
        await runs_repo.record_check(session, run.run_id, result.model_dump(mode='json'))
        if result.passed:
            await runs_repo.advance_check_group(session, target.target_key)


async def _finish(
    ctx: JobContext,
    verify_id: uuid.UUID,
    run: RunRow,
    result: BackupVerifyResult,
    *,
    restored: bool,
) -> None:
    """End the verify row; a restore test's result is also written on the backup it tested."""
    document = result.model_dump(mode='json')
    async with ctx.session() as session:
        await runs_repo.finish_verify(
            session,
            verify_id,
            status='succeeded' if result.passed else 'failed',
            error_code=result.error_code,
            verify=document,
        )
        if restored:
            await runs_repo.record_restore_test(session, run.run_id, document, passed=result.passed)


# --- the route ------------------------------------------------------------------------------------------


def _wire_id(raw: str, what: str) -> uuid.UUID:
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise rejection(404, 'not_found', f'There is no {what} {raw}.') from None


async def start_verify(
    session: AsyncSession, target_id: str, body: BackupVerifyRequest
) -> JobRefWire:
    """``POST /curation/backup/targets/{target_id}/verify``: restore one backup of the target on the scratch server
    and count it, or (``body.mode`` ``check``) read the repository's data without restoring, as a job.
    ``body.run_id`` names the backup; ``None`` is the newest.

    Raises:
        RequestRejectedError: 404 for an unknown target or backup; 409 ``job_busy`` while another backup job runs.
    """
    async with deployment_tx(session, _REASON):
        target = await targets.target_or_404(session, target_id)
        params: dict[str, Any] = {'target_id': str(target.target_id), 'mode': body.mode}
        if body.run_id is not None:
            run = await runs_repo.run_by_id(
                session, target.target_key, _wire_id(body.run_id, 'backup')
            )
            if not _holds_a_copy(run):
                raise rejection(
                    404, 'not_found', f'There is no backup {body.run_id} of this place.'
                )
            params['run_id'] = str(run.run_id)
    started = await start_job(session, JOB_KIND, None, params=params, requested_by='api')
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)
