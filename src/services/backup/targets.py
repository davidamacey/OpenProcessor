"""The backup targets the screen serves and patches: one overview, one patch, and the wire each row becomes.

Targets are made and deleted, and their credentials set, only by the server's command line (``backup target add``):
an API with no login takes no secret. This module reads every target with its newest run, newest restore point
and newest verified run (one statement each over all targets), and changes the columns of ``PATCHABLE`` after
checking them. The state of a target and its colour are computed here and served, never in the frontend.
The state itself is :mod:`state` and the next due moment :mod:`schedule`.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from botocore.exceptions import BotoCoreError, ClientError

from src.clients.restic import CREDENTIAL_VARIABLES, ResticClient, ResticRepo
from src.clients.storage.s3 import s3_store
from src.config.storage import scratch_root, store_is_bucket, store_s3_settings
from src.core.exceptions import RequestRejectedError
from src.db.repos import backup_runs as runs_repo, backup_targets as repo
from src.db.session import async_session_factory, deployment_tx
from src.domain import backup_words as words
from src.domain.library_day import zone_names
from src.domain.list_totals import TOTAL_CAP
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.backup import (
    BackupIncludes,
    BackupOverview,
    BackupRun,
    BackupRuns,
    BackupSchedule,
    BackupTarget,
    BackupTargetPatch,
    BackupVerifyResult,
    BucketVersioning,
    KeptDatabase,
    MaintenanceState,
    RestorePoint,
    RestorePoints,
    RetentionPolicy,
)
from src.schemas.curation.config_common import JobRefWire
from src.services.backup import schedule
from src.services.backup.state import TargetFacts, target_state
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.jobs.service import start_job
from src.services.jobs.status import get_job
from src.services.projects.membership import acting_person
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow

logger = logging.getLogger(__name__)

ADD_TARGET_COMMAND = './openprocessor backup target add NAME --repository URL'
ADD_TARGET_HINT = (
    'To add a place to back up to (another disk, a NAS, a bucket), run this on the server '
    'with your own name and place. Passwords are never typed here.'
)
BACKUP_SECRETS_DIR = Path('/run/secrets/op_backup')
"""The worker's read-only mount of ``secrets/backup``: ``<name>/repository_password`` and, for a bucket or a REST
server, one file per credential variable named like the variable (``AWS_ACCESS_KEY_ID``)."""
REPOSITORY_KEY_FILE = 'repository_password'
_REASON = 'backup targets: one deployment-wide table, read and changed whole'


@dataclass(frozen=True)
class BucketFacts:
    """What the bucket store says of its versioning, served on every target (the store is one per install)."""

    versioning: BucketVersioning
    message: str | None


_VERSIONING_STATES: dict[str | None, BucketVersioning] = {
    'Enabled': 'enabled',
    'Suspended': 'suspended',
    None: 'off',
}


def _versioning_blocking() -> BucketFacts:
    try:
        status = s3_store(store_s3_settings()).versioning_status()
    except (ClientError, BotoCoreError) as exc:
        logger.warning('backup_bucket_versioning_unreadable', exc_info=True)
        return BucketFacts(
            'unknown', words.bucket_versioning_message('unknown', type(exc).__name__)
        )
    state = _VERSIONING_STATES.get(status, 'unknown')
    return BucketFacts(state, words.bucket_versioning_message(state, f'status {status}'))


async def read_bucket_facts(*, bucket: bool) -> BucketFacts | None:
    """The versioning of the store's bucket, read once off the event loop; ``None`` for a store that is not one."""
    return await asyncio.to_thread(_versioning_blocking) if bucket else None


def _iso(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def _photos(run: RunRow) -> int | None:
    counts = (run.manifest or {}).get('row_counts')
    photos = counts.get('photos') if isinstance(counts, dict) else None
    return photos if isinstance(photos, int) else None


def _left_out(run: RunRow) -> list[str]:
    """The file names the run could not read (``manifest.unreadable``), for a partial run's sentence."""
    paths = (run.manifest or {}).get('unreadable')
    return [Path(p).name for p in paths] if isinstance(paths, list) else []


def run_wire(run: RunRow) -> BackupRun:
    """A run as the screen reads it: its served sentence and colour, and its check when it has one."""
    verify = None if run.verify is None else BackupVerifyResult.model_validate(run.verify)
    return BackupRun(
        run_id=str(run.run_id),
        target_id=str(run.target_id),
        kind=cast('Any', run.kind),
        status=cast('Any', run.status),
        tone=cast('Any', words.RUN_STATUS_TONES[run.status]),
        started_at=_iso(run.started_at),
        finished_at=_iso(run.finished_at),
        bytes_added=run.bytes_added,
        error_code=cast('Any', run.error_code),
        message=words.run_message(
            run.kind,
            run.status,
            run.error_code,
            photos=_photos(run),
            left_out=_left_out(run),
            not_put_back=words.restore_left_out(run.detail),
        ),
        verified_at=_iso(run.verified_at),
        verify=verify,
        forgotten=run.forgotten_at is not None,
        job_id=None if run.job_id is None else str(run.job_id),
    )


def target_wire(
    row: TargetRow,
    facts: TargetFacts,
    *,
    bucket: bool,
    now: dt.datetime,
    bucket_facts: BucketFacts | None = None,
) -> BackupTarget:
    """A target row and what it did, as the wire."""
    state = target_state(row, facts, now)
    success = facts.last_success
    good = facts.last_good
    verified = facts.last_verified
    last = facts.last_run
    last_error = last.error_code if last is not None and last.status == 'failed' else None
    sentence = words.state_sentence(
        state,
        last_success_ago=None if success is None else _ago(success, now),
        verified_ago=None
        if verified is None or verified.verified_at is None
        else _ago_at(verified.verified_at, now),
        error_code=last_error,
        verify_every_days=row.verify_every_days,
    )
    manifest = (success.manifest or {}) if success is not None else {}
    total = manifest.get('bytes_total')
    left_out = words.not_included(
        originals=row.include_originals,
        bucket=bucket,
        state_files=row.include_state_files,
        promoted_models=row.include_promoted_models,
        install_files=row.include_install_files,
        sources=len(row.include_sources),
    )
    warned = words.originals_warning(originals=row.include_originals, bucket=bucket)
    warnings = [] if warned is None else [warned]
    return BackupTarget(
        target_id=str(row.target_id),
        name=row.name,
        display_name=words.target_title(row.name, row.kind),
        kind=cast('Any', row.kind),
        repository=row.repository,
        place_label=words.PLACE_WORDS[row.kind],
        enabled=row.enabled,
        state=state,
        tone=cast('Any', words.TARGET_STATE_TONES[state]),
        state_message=sentence,
        copies_unavailable=words.copies_unavailable(state),
        see_runs_label=words.see_runs_label(words.TARGET_STATE_TONES[state]),
        primary_act=cast('Any', words.primary_act(state)),
        schedule=BackupSchedule(
            time_zone=row.time_zone, schedule_hour=row.schedule_hour, every_hours=row.every_hours
        ),
        retention=RetentionPolicy(
            keep_daily=row.keep_daily, keep_weekly=row.keep_weekly, keep_monthly=row.keep_monthly
        ),
        includes=BackupIncludes(
            originals=row.include_originals,
            state_files=row.include_state_files,
            promoted_models=row.include_promoted_models,
            install_files=row.include_install_files,
            sources=list(row.include_sources),
        ),
        verify_every_days=row.verify_every_days,
        warnings=warnings,
        not_included=[s for s in left_out if s not in warnings],
        last_run=None if last is None else run_wire(last),
        last_success_at=None if success is None else _iso(success.finished_at),
        last_verified_at=None if good is None else _iso(good.finished_at),
        next_due_at=_iso(schedule.next_due_at(row, success, last, now)),
        bytes_total=total if isinstance(total, int) else None,
        bucket_versioning=None if bucket_facts is None else bucket_facts.versioning,
        bucket_versioning_message=None if bucket_facts is None else bucket_facts.message,
    )


def _ago(run: RunRow, now: dt.datetime) -> str:
    return _ago_at(run.finished_at or run.started_at, now)


def _ago_at(moment: dt.datetime, now: dt.datetime) -> str:
    return words.ago_words((now - moment).total_seconds())


def kept_database_wire(
    newest: RunRow | None, now_counts: dict[str, int] | None = None
) -> KeptDatabase | None:
    """The library kept from before a restore, while the install's newest restore step is that restore.

    ``now_counts`` is the catalog estimate now: against the counts recorded when the restore finished it says
    what undoing the restore would lose.
    """
    if newest is None or newest.kind != 'restore':
        return None
    kept = (newest.detail or {}).get('kept_database')
    if not isinstance(kept, dict):
        return None
    size = int(kept.get('size_bytes') or 0)
    sentence, undo, discard = words.kept_sentences(size)
    return KeptDatabase(
        run_id=str(newest.run_id),
        created_at=kept.get('created_at') or _iso(newest.finished_at),
        size_bytes=size,
        sentence=sentence,
        undo_message=undo,
        discard_message=discard,
        lost_by_undo=_lost_since(
            (newest.detail or {}).get('restored_counts'), now_counts, since='the restore'
        ),
    )


def checked_patch(
    body: BackupTargetPatch,
    *,
    bucket: bool,
    known_sources: set[str],
    current: TargetRow | None = None,
) -> dict[str, Any]:
    """The columns a patch changes, after the checks the database cannot word: a known time zone, sources that
    exist, no originals on a bucket store, and a retention that keeps something.

    Raises:
        RequestRejectedError: 422 ``invalid_request`` with the reason, or 409 for originals on a bucket.
    """
    changes = body.model_dump(exclude_unset=True)
    if 'time_zone' in changes and changes['time_zone'] not in zone_names():
        raise rejection(
            422,
            'invalid_request',
            f'time_zone: {changes["time_zone"]!r} is not a zone name this build knows',
        )
    if 'include_sources' in changes:
        wanted = list(dict.fromkeys(changes['include_sources']))
        missing = [s for s in wanted if s not in known_sources]
        if missing:
            raise rejection(
                422, 'invalid_request', f'include_sources: no such source: {", ".join(missing)}'
            )
        changes['include_sources'] = wanted
    if changes.get('include_originals') and bucket:
        raise rejection(409, 'invalid_request', words.BUCKET_ORIGINALS_REFUSAL)
    if current is not None and {'keep_daily', 'keep_weekly', 'keep_monthly'} & changes.keys():
        kept = [
            changes.get(k, getattr(current, k))
            for k in ('keep_daily', 'keep_weekly', 'keep_monthly')
        ]
        if not any(kept):
            raise rejection(
                422,
                'invalid_request',
                'retention: keep at least one daily, weekly or monthly copy, or every backup would be removed',
            )
    return changes


def _source_ids(ids: list[str]) -> list[uuid.UUID]:
    found = []
    for raw in ids:
        parsed = parse_dashed(raw)
        if parsed is None:
            raise rejection(422, 'invalid_request', f'include_sources: {raw!r} is not a source id')
        found.append(parsed)
    return found


def _target_id(raw: str) -> uuid.UUID:
    parsed = parse_dashed(raw)
    if parsed is None:
        raise rejection(404, 'not_found', f'There is no backup place {raw}.')
    return parsed


async def restore_can_be_undone() -> bool:
    """Whether the library from before the newest restore is still kept."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        newest = await runs_repo.newest_restore_step(session)
    return newest is not None and newest.kind == 'restore'


async def overview(
    session: AsyncSession, maintenance: MaintenanceState, *, now: dt.datetime | None = None
) -> BackupOverview:
    """``GET /curation/backup``: every target with its state, the kept database, the maintenance state."""
    at = now or dt.datetime.now(dt.UTC)
    bucket = store_is_bucket()
    versioning = await read_bucket_facts(bucket=bucket)
    async with deployment_tx(session, _REASON):
        rows = await repo.list_all(session)
        last = await runs_repo.last_runs(session)
        success = await runs_repo.last_successes(session)
        verified = await runs_repo.last_verified(session)
        good = await runs_repo.last_good(session)
        newest = await runs_repo.newest_restore_step(session)
        now_counts = (
            await runs_repo.table_estimates(session)
            if newest is not None and newest.kind == 'restore'
            else None
        )
    return BackupOverview(
        targets=[
            target_wire(
                r,
                TargetFacts(
                    last.get(r.target_key),
                    success.get(r.target_key),
                    verified.get(r.target_key),
                    good.get(r.target_key),
                ),
                bucket=bucket,
                now=at,
                bucket_facts=versioning,
            )
            for r in rows
        ],
        kept_database=kept_database_wire(newest, now_counts),
        maintenance=maintenance,
        add_target_hint=ADD_TARGET_HINT,
        add_target_command=ADD_TARGET_COMMAND,
        time_zones=list(zone_names()),
    )


async def patch_target(
    session: AsyncSession,
    target_id: str,
    body: BackupTargetPatch,
    *,
    now: dt.datetime | None = None,
) -> BackupTarget:
    """``PATCH /curation/backup/targets/{target_id}``: change the fields sent and answer the target.

    Raises:
        RequestRejectedError: 404 for an unknown target, 422 or 409 for a value the checks refuse.
    """
    wire_id = _target_id(target_id)
    at = now or dt.datetime.now(dt.UTC)
    bucket = store_is_bucket()
    versioning = await read_bucket_facts(bucket=bucket)
    async with deployment_tx(session, _REASON):
        current = await repo.get_by_id(session, wire_id)
        if current is None:
            raise rejection(404, 'not_found', f'There is no backup place {target_id}.')
        asked = body.include_sources or []
        known = {str(k) for k in await repo.sources_by_id(session, _source_ids(asked))}
        changes = checked_patch(body, bucket=bucket, known_sources=known, current=current)
        row = await repo.patch(session, current.target_key, changes)
        if row is None:
            raise rejection(404, 'not_found', f'There is no backup place {target_id}.')
        facts = TargetFacts(
            (await runs_repo.last_runs(session)).get(row.target_key),
            (await runs_repo.last_successes(session)).get(row.target_key),
            (await runs_repo.last_verified(session)).get(row.target_key),
            (await runs_repo.last_good(session)).get(row.target_key),
        )
    return target_wire(row, facts, bucket=bucket, now=at, bucket_facts=versioning)


def restic_client_for(target: TargetRow) -> ResticClient:
    """The restic client of a target: its repository string, its password file and the credential files that
    exist, with restic's cache under the backup scratch folder (a bucket repository downloads its indexes
    otherwise on every call). The one place a target's secrets are named.
    """
    folder = BACKUP_SECRETS_DIR / target.name
    credentials = {
        variable: folder / variable
        for variable in sorted(CREDENTIAL_VARIABLES)
        if (folder / variable).is_file()
    }
    cache = scratch_root() / 'backup' / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    return ResticClient(
        ResticRepo(
            repository=target.repository,
            password_file=folder / REPOSITORY_KEY_FILE,
            cache_dir=cache,
            credential_files=credentials,
        )
    )


# --- a target's runs and restore points ----------------------------------------------------------------

SORT_ID = 'backup_runs'
FIRST_PAGE = runs_repo.FIRST_AFTER
JOB_KIND = 'backup_run'
JOB_LABEL = 'Backup'


@dataclass(frozen=True)
class LastRestore:
    """How long the install's last restore took and how big the database it restored was."""

    seconds: float
    size_bytes: int


def last_restore_of(run: RunRow | None) -> LastRestore | None:
    """The measured restore of a finished ``restore`` row that recorded the size it restored
    (``detail.size_bytes``, written by the restore); ``None`` otherwise."""
    if run is None or run.kind != 'restore' or run.finished_at is None:
        return None
    size = (run.detail or {}).get('size_bytes')
    if not isinstance(size, int) or size <= 0:
        return None
    return LastRestore((run.finished_at - run.started_at).total_seconds(), size)


def run_cursor(run_key: int) -> str:
    return encode_cursor(SORT_ID, [run_key])


def after_of(cursor: str | None) -> int:
    """The ``run_key`` a page starts after, or the first page.

    Raises:
        CursorError: the cursor is garbage or belongs to another list.
    """
    if cursor is None:
        return FIRST_PAGE
    try:
        return int(decode_cursor(cursor, sort_id=SORT_ID)[0])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one the backup list served'
        raise CursorError(msg) from exc


def page_of(rows: list[RunRow], limit: int) -> tuple[list[RunRow], str | None]:
    """A page of ``limit`` from ``limit + 1`` rows read, and the cursor when a row was left."""
    page = rows[:limit]
    return page, run_cursor(page[-1].run_key) if len(rows) > limit and page else None


def _manifest_counts(run: RunRow) -> dict[str, Any]:
    counts = (run.manifest or {}).get('row_counts')
    return counts if isinstance(counts, dict) else {}


def _lost_since(then: object, now_counts: dict[str, int] | None, *, since: str) -> str | None:
    """What going back to a moment loses: the growth of each counted table since ``then``, in words, or ``None``
    when either count is missing or not yet estimated."""
    if now_counts is None or not isinstance(then, dict):
        return None
    deltas = []
    for table in runs_repo.COUNTED_TABLES:
        before, now = then.get(table), now_counts.get(table)
        if not isinstance(before, int) or before < 0 or now is None or now < 0:
            return None
        deltas.append(now - before)
    return words.lost_sentence(*deltas, since=since)


def restore_point_wire(
    run: RunRow,
    target: TargetRow,
    *,
    estimate: LastRestore | None,
    now_counts: dict[str, int] | None,
) -> RestorePoint:
    """A good run as a restore point: its time in the target's zone, the phrase to type, what it holds, and
    what restoring it costs and loses."""
    taken = run.finished_at or run.started_at
    label = words.moment_words(taken, target.time_zone)
    manifest = run.manifest or {}
    size = manifest.get('bytes_total')
    size_bytes = size if isinstance(size, int) else 0
    models = manifest.get('promoted_models')
    minutes = None
    if estimate is not None and size_bytes > 0 and estimate.size_bytes > 0:
        minutes = math.ceil(estimate.seconds * size_bytes / estimate.size_bytes / 60)
    return RestorePoint(
        run_id=str(run.run_id),
        taken_at=_iso(taken),
        label=label,
        size_bytes=size_bytes,
        verified=run.verified_at is not None,
        verified_at=_iso(run.verified_at),
        confirm_phrase=words.RESTORE_CONFIRM_WORD,
        estimate_minutes=minutes,
        lost_by_restoring=_lost_since(
            _manifest_counts(run), now_counts, since='this copy was made'
        ),
        while_running=words.RESTORE_WHILE_RUNNING,
        summary=words.point_summary(_photos(run), len(models) if isinstance(models, list) else 0),
        note=words.partial_message(_left_out(run), run.error_code)
        if run.status == 'partial'
        else '',
    )


async def target_or_404(session: AsyncSession, target_id: str) -> TargetRow:
    """The target a wire id names; 404 ``not_found`` for a malformed or unknown id."""
    target = await repo.get_by_id(session, _target_id(target_id))
    if target is None:
        raise rejection(404, 'not_found', f'There is no backup place {target_id}.')
    return target


async def list_runs(
    session: AsyncSession, target_id: str, cursor: str | None, limit: int
) -> BackupRuns:
    """``GET /curation/backup/targets/{target_id}/runs``: newest first, by cursor.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
        RequestRejectedError: 404 for an unknown target.
    """
    after = after_of(cursor)
    async with deployment_tx(session, _REASON):
        target = await target_or_404(session, target_id)
        rows = await runs_repo.runs_page(session, target.target_key, after, limit + 1)
        counted = await runs_repo.count_runs(
            session, target.target_key, TOTAL_CAP + 1, points=False
        )
    page, next_cursor = page_of(rows, limit)
    return BackupRuns(
        runs=[run_wire(r) for r in page],
        next_cursor=next_cursor,
        total=min(counted, TOTAL_CAP),
        total_capped=counted > TOTAL_CAP,
    )


async def list_restore_points(
    session: AsyncSession, target_id: str, cursor: str | None, limit: int
) -> RestorePoints:
    """``GET /curation/backup/targets/{target_id}/restore_points``: newest first, by cursor.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
        RequestRejectedError: 404 for an unknown target.
    """
    after = after_of(cursor)
    async with deployment_tx(session, _REASON):
        target = await target_or_404(session, target_id)
        rows = await runs_repo.points_page(session, target.target_key, after, limit + 1)
        counted = await runs_repo.count_runs(session, target.target_key, TOTAL_CAP + 1, points=True)
        estimate = last_restore_of(await runs_repo.last_restore(session))
        now_counts = await runs_repo.table_estimates(session)
    page, next_cursor = page_of(rows, limit)
    return RestorePoints(
        points=[
            restore_point_wire(r, target, estimate=estimate, now_counts=now_counts) for r in page
        ],
        next_cursor=next_cursor,
        total=min(counted, TOTAL_CAP),
        total_capped=counted > TOTAL_CAP,
    )


async def _is_readable_backup_run(session: AsyncSession, job_id: str) -> bool:
    """Whether the job holding the backup group is a backup run this person may poll: the busy answer
    names it, but another kind (a check, a restore) or a job another person started is a 404 at
    ``GET /jobs/{id}``, so handing out its id sends the caller to a job that "does not exist"."""
    try:
        view = await get_job(session, uuid.UUID(job_id), project=None, requested_by=acting_person())
    except RequestRejectedError:
        return False
    return view.kind == JOB_KIND


async def start_run(session: AsyncSession, target_id: str) -> JobRefWire:
    """``POST /curation/backup/targets/{target_id}/run``: back up now; while a backup job runs, answer that job.

    Raises:
        RequestRejectedError: 404 for an unknown target.
    """
    async with deployment_tx(session, _REASON):
        target = await target_or_404(session, target_id)
    try:
        started = await start_job(
            session, JOB_KIND, None, params={'target_id': str(target.target_id)}, requested_by='api'
        )
    except RequestRejectedError as exc:
        active = exc.detail.get('active_job_id') if isinstance(exc.detail, dict) else None
        busy = isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'
        if not busy or not active or not await _is_readable_backup_run(session, str(active)):
            raise
        return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(active), label=JOB_LABEL)
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)
