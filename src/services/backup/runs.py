"""The backup run: copy the files, read the manifest under an exported snapshot, dump the database, copy again.

Order (chapter 11, ``INTERFACE.md`` section 6, "A backup run"):

1. ``cat config`` of the repository: a missing repository is ``target_missing`` and is never initialised, a wrong
   password is ``wrong_password``, a local target with too little room is ``target_full``.
2. File pass A: the included folders and files, tagged ``op``, ``run:<id>``, ``files``.
3. One ``REPEATABLE READ`` transaction exports its snapshot and reads the manifest (:mod:`manifest`).
4. ``pg_dump --snapshot=<id>`` streams into ``restic backup --stdin-from-command``, tagged ``op``, ``run:<id>``,
   ``db`` (PostgreSQL 18 ``pg_dump``; restic "backup": a producer that exits non-zero makes no snapshot). The
   transaction is kept busy while it runs.
5. File pass B with ``--parent`` pass A (only new files are read) and the manifest file.

An upload committed between pass A and the export is in the dump and in pass B. A restic exit 3 still wrote its
snapshot; the run is ``partial`` only when every unreadable path is a file the manifest does not name or one erased
inside the run, otherwise ``failed`` with ``source_unreadable``.

A failed run's snapshots are recorded on its (failed) row. A database without that row (an older restored copy, a
new install) sees only the repository, and a run that failed after its last pass started looks complete there. A
restic snapshot cannot be re-tagged by the client, so such a run writes one more small snapshot tagged ``op``,
``run:<id>``, ``failed``, which the reconcile reads. A run whose worker was killed writes none.

``execute`` holds the order and is given its collaborators (:class:`Deps`) so it needs no database to be tested;
``run_backup_job`` is the job handler that supplies the real ones. ``pg_dump`` is started only by restic, from the
argument list of :func:`dump_command`; the owner role's password reaches it through a ``PGPASSFILE`` in the job's
scratch folder, never an argument.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from sqlalchemy.exc import SQLAlchemyError

from src.clients.restic import (
    DUMP_TAG,
    RepositoryLockedError,
    RepositoryMissingError,
    ResticError,
    WrongPasswordError,
)
from src.clients.storage.scratch import ScratchFolder
from src.config.database import DatabaseSettings
from src.core.logging import get_logger
from src.db.repos import backup_runs as runs_repo, backup_targets as targets_repo
from src.domain import backup_policy as policy, backup_words as words
from src.domain.job_failure import JobFailedError
from src.services.backup import manifest as manifest_mod, reconcile, sources, targets
from src.services.training import model_registry
from src.utils import maintenance_state


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from src.clients.restic import BackupSummary, ProgressCallback, RepoConfig
    from src.db.repos.backup_targets import TargetRow
    from src.services.backup.manifest import SnapshotFacts
    from src.services.backup.sources import SourcePlan
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KEEPALIVE_S: Final = 30.0
MIN_FREE_BYTES: Final = 1 << 30
"""A local target needs the larger of this and twice the last run's added bytes free (``target_full``)."""
CAT_TIMEOUT_S: Final = 300.0
FILES_PASS_TIMEOUT_S: Final = 8 * 3600.0
DUMP_TIMEOUT_S: Final = 2 * 3600.0
LAST_PASS_TIMEOUT_S: Final = 3600.0
MARKER_TIMEOUT_S: Final = 300.0
"""The calls of one run add up to under the job kind's soft limit (``config/job_kinds/backup.py``)."""
DUMP_FILENAME: Final = 'openprocessor.dump'
_SNAPSHOT_ID: Final = re.compile(r'[0-9A-Fa-f]{1,16}(-[0-9A-Fa-f]{1,16}){1,2}')


class Backend(Protocol):
    """The part of :class:`src.clients.restic.ResticClient` a run calls."""

    def unlock(self, *, timeout_s: float) -> None: ...

    def cat_config(self, *, timeout_s: float) -> RepoConfig: ...

    def backup_paths(
        self,
        paths: Sequence[str] = (),
        *,
        tags: Sequence[str],
        timeout_s: float,
        parent: str | None = None,
        files_from_raw: Path | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> BackupSummary: ...

    def backup_stdin_command(
        self,
        argv: Sequence[str],
        *,
        filename: str,
        tags: Sequence[str],
        timeout_s: float,
        producer_env: Mapping[str, str] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> BackupSummary: ...


class Snapshot(Protocol):
    """An exported snapshot (:class:`manifest.SnapshotExport`)."""

    @property
    def snapshot_id(self) -> str: ...

    @property
    def facts(self) -> SnapshotFacts: ...

    def open(self) -> None: ...

    def ping(self) -> None: ...

    def named_keys(self, keys: Sequence[str]) -> set[str]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Deps:
    client: Backend
    make_snapshot: Callable[[], Snapshot]
    keys_held: Callable[[Sequence[str]], Awaitable[set[str]]]
    """The storage keys among these some photo holds now (a fresh read, not the exported snapshot)."""
    progress: Callable[[int, int | None, str], Awaitable[None]]
    free_bytes: Callable[[Path], int]
    cancelled: Callable[[], bool]


@dataclass(frozen=True)
class RunSetup:
    run_id: uuid.UUID
    target: TargetRow
    plan: SourcePlan
    promoted_models: tuple[str, ...]
    store_dir: Path | None
    database: DatabaseSettings
    scratch: Path
    last_bytes_added: int | None
    started_at: dt.datetime


@dataclass(frozen=True)
class RunResult:
    status: str
    db_snapshot: str
    files_snapshots: tuple[str, ...]
    schema_revision: str | None
    manifest: dict[str, Any]
    bytes_added: int


class BackupFailedError(Exception):
    """The run ended failed. ``code`` is the served error code (``backup_interrupted`` when no reason of its own
    fits); the snapshots a failed run still made are kept so its row records them."""

    def __init__(
        self,
        code: str,
        *,
        db_snapshot: str | None = None,
        files_snapshots: Sequence[str] = (),
    ) -> None:
        super().__init__(code)
        self.code = code
        self.db_snapshot = db_snapshot
        self.files_snapshots = tuple(files_snapshots)


# --- the dump ---------------------------------------------------------------------------------------------


def dump_command(settings: DatabaseSettings, snapshot_id: str) -> list[str]:
    """The ``pg_dump`` argument list restic starts: the exported snapshot, the owner role, the policy's flags and no
    password (it comes from ``PGPASSFILE``).

    Raises:
        ValueError: ``snapshot_id`` is not a PostgreSQL snapshot identifier.
    """
    if not _SNAPSHOT_ID.fullmatch(snapshot_id):
        raise ValueError(f'not a snapshot identifier: {snapshot_id!r}')
    return [
        'pg_dump',
        '--host',
        settings.direct_host,
        '--port',
        str(settings.port),
        '--username',
        settings.user('owner'),
        '--dbname',
        settings.name,
        '--no-password',
        f'--format={policy.DUMP_FORMAT}',
        f'--compress={policy.DUMP_COMPRESSION}',
        f'--snapshot={snapshot_id}',
        *(f'--exclude-table-data={table}' for table in policy.EXCLUDE_TABLE_DATA),
    ]


def write_pgpass(settings: DatabaseSettings, folder: Path) -> Path:
    """The owner role's ``pgpass`` file (mode 0600, libpq ignores a wider one) in ``folder``.

    libpq passfile format: ``hostname:port:database:username:password`` with ``\\`` and ``:`` escaped by a
    backslash (https://www.postgresql.org/docs/18/libpq-pgpass.html).
    """

    def escaped(value: str) -> str:
        return value.replace('\\', '\\\\').replace(':', '\\:')

    line = ':'.join(
        [
            escaped(settings.direct_host),
            str(settings.port),
            escaped(settings.name),
            escaped(settings.user('owner')),
            escaped(settings.password('owner')),
        ]
    )
    path = folder / 'pgpass'
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        handle.write(line + '\n')
    return path


# --- the order of the run ----------------------------------------------------------------------------------


def _tags(run_id: uuid.UUID, kind: str) -> list[str]:
    return ['op', f'run:{run_id}', kind]


def _code(exc: Exception, stage: str) -> str:
    if isinstance(exc, RepositoryMissingError):
        return 'target_missing'
    if isinstance(exc, WrongPasswordError):
        return 'wrong_password'
    if isinstance(exc, RepositoryLockedError):
        return 'repository_locked'
    return 'dump_failed' if stage == 'dump' else words.INTERRUPTED_CODE


def _progress_for(
    loop: asyncio.AbstractEventLoop, deps: Deps, stage: str
) -> Callable[[dict[str, Any]], None]:
    def on_status(message: dict[str, Any]) -> None:
        total = message.get('total_bytes')
        asyncio.run_coroutine_threadsafe(
            _report(deps, int(message.get('bytes_done', 0)), int(total) if total else None, stage),
            loop,
        )

    return on_status


async def _report(deps: Deps, done: int, total: int | None, stage: str) -> None:
    await deps.progress(done, total, stage)


async def _pinging[T](snapshot: Snapshot | None, work: Callable[[], T]) -> T:
    """Run blocking ``work`` in a thread; while it runs, keep the exported snapshot's transaction busy."""
    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=KEEPALIVE_S)
            if done:
                return task.result()
            if snapshot is not None:
                await asyncio.to_thread(snapshot.ping)
    finally:
        if not task.done():
            await asyncio.wait({task})


def _file_list(setup: RunSetup) -> Path | None:
    if not setup.plan.files:
        return None
    path = setup.scratch / 'files.list'
    path.write_bytes(b''.join(str(f).encode() + b'\0' for f in setup.plan.files))
    return path


async def _check_target(setup: RunSetup, deps: Deps) -> None:
    await asyncio.to_thread(deps.client.unlock, timeout_s=CAT_TIMEOUT_S)
    await asyncio.to_thread(deps.client.cat_config, timeout_s=CAT_TIMEOUT_S)
    if setup.target.kind == 'local':
        need = max(2 * (setup.last_bytes_added or 0), MIN_FREE_BYTES)
        if deps.free_bytes(_repository_path(setup.target)) < need:
            raise BackupFailedError('target_full')


def _repository_path(target: TargetRow) -> Path:
    return Path(target.repository)


def _key_of(path: str, store: Path | None) -> str | None:
    """The storage key of an uploaded original's file, or ``None`` for any other path."""
    if store is None:
        return None
    try:
        parts = Path(path).relative_to(store).parts
    except ValueError:
        return None
    if len(parts) >= 4 and parts[0] == 'projects' and parts[2] == 'originals':
        return 'store/' + '/'.join(parts)
    return None


async def _unexplained(
    paths: Sequence[str], setup: RunSetup, snapshot: Snapshot, deps: Deps
) -> list[str]:
    """The unreadable paths no good reason accounts for.

    An uploaded original is explained when the exported snapshot does not name it (it arrived after the export) or
    when it is gone from disk and from the library now (erased inside the run). A hard link of the readable tree is
    explained when it is gone. Any other path is a file the run should have copied.
    """
    keys = {p: _key_of(p, setup.store_dir) for p in paths}
    wanted = [k for k in keys.values() if k is not None]
    named = await asyncio.to_thread(snapshot.named_keys, wanted)
    held = await deps.keys_held(sorted(named)) if named else set()
    readable = setup.store_dir / sources.READABLE_FOLDER if setup.store_dir is not None else None
    left = []
    for path in paths:
        key = keys[path]
        gone = not await asyncio.to_thread(Path(path).exists)
        if key is not None:
            if key in named and not (gone and key not in held):
                left.append(path)
        elif readable is None or not (gone and Path(path).is_relative_to(readable)):
            left.append(path)
    return left


async def execute(setup: RunSetup, deps: Deps) -> RunResult:
    """Run the five steps in order and return what the run holds.

    Raises:
        BackupFailedError: the run ended failed; the snapshots it made are on the exception.
    """
    loop = asyncio.get_running_loop()
    files: list[str] = []
    db_snapshot: str | None = None
    stage = 'check'
    snapshot: Snapshot | None = None
    judged = False
    try:
        await _check_target(setup, deps)
        listed = _file_list(setup)
        folders = [str(p) for p in setup.plan.folders]
        unreadable: list[str] = []
        truncated = False
        added = 0
        if folders or listed is not None:
            stage = 'files'
            first = await asyncio.to_thread(
                deps.client.backup_paths,
                folders,
                tags=_tags(setup.run_id, 'files'),
                timeout_s=FILES_PASS_TIMEOUT_S,
                files_from_raw=listed,
                on_progress=_progress_for(loop, deps, 'files'),
            )
            files.append(first.snapshot_id)
            unreadable += first.unreadable
            truncated |= first.unreadable_truncated
            added += first.data_added
        _stop_if_cancelled(deps, db_snapshot, files)
        stage = 'dump'
        snapshot = deps.make_snapshot()
        await asyncio.to_thread(snapshot.open)
        pgpass = write_pgpass(setup.database, setup.scratch)
        dump = await _pinging(
            snapshot,
            lambda: deps.client.backup_stdin_command(
                dump_command(setup.database, snapshot.snapshot_id if snapshot else ''),
                filename=DUMP_FILENAME,
                tags=_tags(setup.run_id, DUMP_TAG),
                timeout_s=DUMP_TIMEOUT_S,
                producer_env={'PGPASSFILE': str(pgpass), 'PGSSLMODE': setup.database.sslmode},
                on_progress=_progress_for(loop, deps, 'database'),
            ),
        )
        db_snapshot = dump.snapshot_id
        added += dump.data_added
        stage = 'last'
        document = manifest_mod.build_manifest(
            run_id=str(setup.run_id),
            target_name=setup.target.name,
            created_at=setup.started_at,
            facts=snapshot.facts,
            plan=setup.plan,
            promoted_models=setup.promoted_models,
            db_snapshot=db_snapshot,
            files_snapshots=files,
            unreadable=unreadable,
            bytes_total=dump.total_bytes_processed,
        )
        folder = setup.scratch / manifest_mod.MANIFEST_FOLDER
        folder.mkdir()
        (folder / manifest_mod.MANIFEST_FILE).write_bytes(manifest_mod.manifest_bytes(document))
        last = await _pinging(
            snapshot,
            lambda: deps.client.backup_paths(
                [*folders, str(folder)],
                tags=_tags(setup.run_id, 'files'),
                timeout_s=LAST_PASS_TIMEOUT_S,
                parent=files[0] if files else None,
                files_from_raw=listed,
                on_progress=_progress_for(loop, deps, 'finishing'),
            ),
        )
        files.append(last.snapshot_id)
        added += last.data_added
        unreadable += last.unreadable
        truncated |= last.unreadable_truncated
        status = await _judge(unreadable, truncated, setup, snapshot, deps)
        document['bytes_total'] += last.total_bytes_processed
        document['snapshots'] = {'db_snapshot': db_snapshot, 'files_snapshots': list(files)}
        document['unreadable'] = unreadable
        judged = True
        return RunResult(
            status=status,
            db_snapshot=db_snapshot,
            files_snapshots=tuple(files),
            schema_revision=snapshot.facts.schema_revision,
            manifest=document,
            bytes_added=added,
        )
    except BackupFailedError as failure:
        raise BackupFailedError(
            failure.code,
            db_snapshot=failure.db_snapshot or db_snapshot,
            files_snapshots=failure.files_snapshots or files,
        ) from None
    except (ResticError, SQLAlchemyError, OSError) as exc:
        logger.warning('backup_run_failed', stage=stage, error=type(exc).__name__)
        raise BackupFailedError(
            _code(exc, stage), db_snapshot=db_snapshot, files_snapshots=files
        ) from exc
    finally:
        try:
            if stage == 'last' and not judged:
                await _mark_failed(setup, deps)
        finally:
            # closing a dead connection raises, which must not cost the marker
            if snapshot is not None:
                await asyncio.to_thread(snapshot.close)


async def _mark_failed(setup: RunSetup, deps: Deps) -> None:
    """Tell the repository this run failed: it may hold the run's dump and last file pass.

    The next prune removes a marked run's snapshots, the marker with them (:mod:`retention`); until then the
    reconcile leaves the run out. A marker that cannot be written is logged; the run keeps its own failure.
    """
    try:
        path = setup.scratch / f'failed-{setup.run_id}'
        path.write_text(f'run {setup.run_id} failed\n', encoding='utf-8')
        await asyncio.to_thread(
            deps.client.backup_paths,
            [str(path)],
            tags=_tags(setup.run_id, reconcile.FAILED_TAG),
            timeout_s=MARKER_TIMEOUT_S,
        )
    except (ResticError, OSError) as exc:
        logger.warning('backup_failed_marker_not_written', error=type(exc).__name__)


def _stop_if_cancelled(deps: Deps, db_snapshot: str | None, files: Sequence[str]) -> None:
    if deps.cancelled():
        raise BackupFailedError(
            words.INTERRUPTED_CODE, db_snapshot=db_snapshot, files_snapshots=files
        )


async def _judge(
    unreadable: Sequence[str],
    truncated: bool,
    setup: RunSetup,
    snapshot: Snapshot,
    deps: Deps,
) -> str:
    if not unreadable and not truncated:
        return 'succeeded'
    if truncated or await _unexplained(unreadable, setup, snapshot, deps):
        raise BackupFailedError('source_unreadable')
    return 'partial'


# --- the job ---------------------------------------------------------------------------------------------


async def run_backup_job(ctx: JobContext) -> dict[str, Any]:
    """``backup_run``: back up the target the job's parameters name, and record the run."""
    wire_id = str(ctx.params.get('target_id') or '')
    run_id = uuid.uuid4()
    started = dt.datetime.now(dt.UTC)
    if maintenance_state.restore_held():
        raise JobFailedError('restore_running', words.ERROR_WORDS['restore_running'])
    async with ctx.session() as session:
        target = await targets_repo.get_by_id(session, uuid.UUID(wire_id))
        if target is None:
            raise JobFailedError('not_found', f'There is no backup place {wire_id}.')
    listed = await _adopt_complete_runs(target)
    async with ctx.session() as session:
        if listed:
            await runs_repo.fail_stale(session, target.target_key)
        await runs_repo.insert_running(session, run_id, target.target_key, ctx.job_id)
        last_bytes = await runs_repo.last_bytes_added(session, target.target_key)
        refs = await targets_repo.sources_by_id(
            session, [uuid.UUID(s) for s in target.include_sources]
        )
    promoted = tuple(m.promotion.triton_model_name for m in await model_registry.all_live())
    folders = {str(i): Path(r.path) for i, r in refs.items() if r.path is not None}
    env = sources.source_env(promoted, folders)
    try:
        plan = sources.plan_sources(target, env)
    except sources.SourcesError as exc:
        logger.warning('backup_sources_unreadable', error=str(exc))
        await _finish_failed(ctx, run_id, 'source_unreadable', None, ())
        raise JobFailedError('source_unreadable', words.ERROR_WORDS['source_unreadable']) from exc
    with ScratchFolder(str(ctx.job_id)) as scratch:
        setup = RunSetup(
            run_id=run_id,
            target=target,
            plan=plan,
            promoted_models=promoted,
            store_dir=env.store_dir,
            database=DatabaseSettings.from_env(),
            scratch=scratch.path,
            last_bytes_added=last_bytes,
            started_at=started,
        )
        deps = Deps(
            client=targets.restic_client_for(target),
            make_snapshot=manifest_mod.SnapshotExport,
            keys_held=lambda keys: _keys_held(ctx, keys),
            progress=ctx.progress,
            free_bytes=lambda path: shutil.disk_usage(path).free,
            cancelled=ctx.cancelled,
        )
        try:
            result = await execute(setup, deps)
        except BackupFailedError as failure:
            await _finish_failed(
                ctx, run_id, failure.code, failure.db_snapshot, failure.files_snapshots
            )
            raise JobFailedError(failure.code, words.ERROR_WORDS[failure.code]) from None
    async with ctx.session() as session:
        await runs_repo.finish(
            session,
            run_id,
            status=result.status,
            error_code=None,
            db_snapshot=result.db_snapshot,
            files_snapshots=result.files_snapshots,
            schema_revision=result.schema_revision,
            manifest=result.manifest,
            bytes_added=result.bytes_added,
        )
    return {'run_id': str(run_id), 'status': result.status, 'bytes_added': result.bytes_added}


async def _adopt_complete_runs(target: TargetRow) -> bool:
    """Close the ``running`` rows whose run the repository holds completely (:mod:`reconcile`), before the rest of
    them are failed. False when the repository cannot say what it holds: the rows then stay ``running``, since a run
    marked failed is pruned."""
    client = targets.restic_client_for(target)
    try:
        await asyncio.to_thread(client.unlock, timeout_s=CAT_TIMEOUT_S)
        await reconcile.reconcile(client, target.target_key)
    except ResticError as exc:
        logger.warning('backup_stale_runs_unjudged', error=str(exc))
        return False
    return True


async def _keys_held(ctx: JobContext, keys: Sequence[str]) -> set[str]:
    async with ctx.session() as session:
        return await runs_repo.keys_held(session, keys)


async def _finish_failed(
    ctx: JobContext,
    run_id: uuid.UUID,
    code: str,
    db_snapshot: str | None,
    files: Sequence[str],
) -> None:
    async with ctx.session() as session:
        await runs_repo.finish(
            session,
            run_id,
            status='failed',
            error_code=code,
            db_snapshot=db_snapshot,
            files_snapshots=files,
            schema_revision=None,
            manifest=None,
            bytes_added=None,
        )
