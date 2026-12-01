"""The backup targets the screen serves and patches: one overview, one patch, and the wire each row becomes.

Targets are made and deleted, and their credentials set, only by the server's command line (``backup target add``):
an API with no login takes no secret. This module reads every target with its newest run, newest restore point
and newest verified run (one statement each over all targets), and changes the columns of ``PATCHABLE`` after
checking them. The state of a target and its colour are computed here and served, never in the frontend.
``overdue`` and ``not_verified`` need the schedule rules of the schedule lane and are not computed here.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from src.clients.restic import CREDENTIAL_VARIABLES, ResticClient, ResticRepo
from src.config.storage import scratch_root, store_is_bucket
from src.db.repos import backup_runs as runs_repo, backup_targets as repo
from src.db.session import deployment_tx
from src.domain import backup_words as words
from src.domain.library_day import zone_names
from src.schemas.curation.backup import (
    BackupIncludes,
    BackupOverview,
    BackupRun,
    BackupSchedule,
    BackupTarget,
    BackupTargetPatch,
    BackupTargetState,
    KeptDatabase,
    MaintenanceState,
    RetentionPolicy,
    VerifyResult,
)
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow

ADD_TARGET_HINT = (
    'To add a place to back up to (another disk, a NAS, a bucket), run '
    '`./openprocessor backup target add` on the server. Passwords are never typed here.'
)
BACKUP_SECRETS_DIR = Path('/run/secrets/op_backup')
"""The worker's read-only mount of ``secrets/backup``: ``<name>/repository_password`` and, for a bucket or a REST
server, one file per credential variable named like the variable (``AWS_ACCESS_KEY_ID``)."""
REPOSITORY_KEY_FILE = 'repository_password'
_REASON = 'backup targets: one deployment-wide table, read and changed whole'


@dataclass(frozen=True)
class TargetFacts:
    """What a target did lately: its newest backup run, newest restore point and newest verified run."""

    last_run: RunRow | None = None
    last_success: RunRow | None = None
    last_verified: RunRow | None = None


def _iso(moment: dt.datetime | None) -> str | None:
    return None if moment is None else moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def _photos(run: RunRow) -> int | None:
    counts = (run.manifest or {}).get('row_counts')
    photos = counts.get('photos') if isinstance(counts, dict) else None
    return photos if isinstance(photos, int) else None


def run_wire(run: RunRow) -> BackupRun:
    """A run as the screen reads it: its served sentence and colour, and its check when it has one."""
    verify = None if run.verify is None else VerifyResult.model_validate(run.verify)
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
        message=words.run_message(run.kind, run.status, run.error_code, photos=_photos(run)),
        verified_at=_iso(run.verified_at),
        verify=verify,
        forgotten=run.forgotten_at is not None,
        job_id=None if run.job_id is None else str(run.job_id),
    )


def target_state(facts: TargetFacts) -> BackupTargetState:
    """The state the newest backup run settles: a refusal names itself, any other failure is ``failing``.

    A run still running leaves the state the last finished run gave.
    """
    last = facts.last_run
    if last is None:
        return 'never_run'
    if last.status == 'failed':
        if last.error_code in ('target_missing', 'target_full', 'wrong_password'):
            return cast('BackupTargetState', last.error_code)
        return 'failing'
    if last.status == 'running' and facts.last_success is None:
        return 'never_run'
    return 'ok'


def target_wire(
    row: TargetRow, facts: TargetFacts, *, bucket: bool, now: dt.datetime
) -> BackupTarget:
    """A target row and what it did, as the wire."""
    state = target_state(facts)
    success = facts.last_success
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
    return BackupTarget(
        target_id=str(row.target_id),
        name=row.name,
        kind=cast('Any', row.kind),
        repository=row.repository,
        enabled=row.enabled,
        state=state,
        tone=cast('Any', words.TARGET_STATE_TONES[state]),
        state_message=sentence,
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
        not_included=words.not_included(
            originals=row.include_originals,
            bucket=bucket,
            state_files=row.include_state_files,
            promoted_models=row.include_promoted_models,
            install_files=row.include_install_files,
            sources=len(row.include_sources),
        ),
        last_run=None if last is None else run_wire(last),
        last_success_at=None if success is None else _iso(success.finished_at),
        last_verified_at=None if verified is None else _iso(verified.verified_at),
        bytes_total=total if isinstance(total, int) else None,
    )


def _ago(run: RunRow, now: dt.datetime) -> str:
    return _ago_at(run.finished_at or run.started_at, now)


def _ago_at(moment: dt.datetime, now: dt.datetime) -> str:
    return words.ago_words((now - moment).total_seconds())


def kept_database_wire(newest: RunRow | None) -> KeptDatabase | None:
    """The library kept from before a restore, while the install's newest restore step is that restore."""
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
        try:
            found.append(uuid.UUID(raw))
        except ValueError:
            raise rejection(
                422, 'invalid_request', f'include_sources: {raw!r} is not a source id'
            ) from None
    return found


def _target_id(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise rejection(404, 'not_found', f'There is no backup place {raw}.') from None


async def overview(
    session: AsyncSession, maintenance: MaintenanceState, *, now: dt.datetime | None = None
) -> BackupOverview:
    """``GET /curation/backup``: every target with its state, the kept database, the maintenance state."""
    at = now or dt.datetime.now(dt.UTC)
    bucket = store_is_bucket()
    async with deployment_tx(session, _REASON):
        rows = await repo.list_all(session)
        last = await runs_repo.last_runs(session)
        success = await runs_repo.last_successes(session)
        verified = await runs_repo.last_verified(session)
        newest = await runs_repo.newest_restore_step(session)
    return BackupOverview(
        targets=[
            target_wire(
                r,
                TargetFacts(
                    last.get(r.target_key), success.get(r.target_key), verified.get(r.target_key)
                ),
                bucket=bucket,
                now=at,
            )
            for r in rows
        ],
        kept_database=kept_database_wire(newest),
        maintenance=maintenance,
        add_target_hint=ADD_TARGET_HINT,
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
        )
    return target_wire(row, facts, bucket=bucket, now=at)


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
