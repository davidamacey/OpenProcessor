"""Curation router sub-module: the backup page's routes (chapter 11). They belong to no project: one install has
one set of backup targets, registered on the projects ``global_router`` under ``/curation``.

``GET /backup`` serves every target with its state, the kept database and the maintenance state;
``PATCH /backup/targets/{target_id}`` changes a target's schedule, retention and includes;
``GET /backup/targets/{target_id}/runs`` and ``.../restore_points`` page a target's history by cursor;
``POST /backup/targets/{target_id}/run`` backs up now and answers the job;
``POST /backup/targets/{target_id}/verify`` restores a copy on a scratch server and counts it, and answers
the job; ``POST /backup/restore`` restores the library to a restore point, and ``.../restore/undo`` and
``.../restore/discard_previous`` take it back or free the library kept from before it, each as a job. A
target is made, and its credentials set, only by the server's command line. Thin adapters over
:mod:`src.services.backup.targets`, :mod:`src.services.backup.verify`, :mod:`src.services.backup.restore`
and :mod:`src.services.backup.finish`.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Query

from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._cursor_params import cursor_refused
from src.routers.curation.maintenance import current_state
from src.routers.curation.projects import global_router
from src.schemas.curation.backup import (
    BackupOverview,
    BackupRuns,
    BackupTarget,
    BackupTargetPatch,
    BackupVerifyRequest,
    MaintenanceState,
    RestorePoints,
    RestoreRequest,
)
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import DEFAULT_PAGE, MAX_PAGE
from src.services.backup import finish, restore, targets, verify
from src.services.curation.list_cursor import CursorError


TAG = 'Backup'
CursorParam = Annotated[str | None, Query(description='The `next_cursor` of the previous page.')]
LimitParam = Annotated[int, Query(ge=1, le=MAX_PAGE)]


def current_maintenance() -> MaintenanceState:
    """The maintenance state the overview carries: what ``GET /curation/maintenance`` serves."""
    return current_state()


@global_router.get('/backup', response_model=BackupOverview, tags=[TAG])
async def get_backup(session: DbSessionDep) -> BackupOverview:
    """Every backup target with its served state and color, what it copies and leaves out, its last run,
    last good backup and size; the library kept from before a restore, and whether the server is in
    maintenance."""
    return await targets.overview(session, current_maintenance())


@global_router.patch('/backup/targets/{target_id}', response_model=BackupTarget, tags=[TAG])
async def patch_backup_target(
    session: DbSessionDep, target_id: str, body: BackupTargetPatch
) -> BackupTarget:
    """Change a target's schedule, retention, includes, check interval or `enabled`: only the fields sent.
    422 for a time zone this build does not know or a source that does not exist; 409 for originals on a
    bucket store."""
    return await targets.patch_target(session, target_id, body)


@global_router.get('/backup/targets/{target_id}/runs', response_model=BackupRuns, tags=[TAG])
async def list_backup_runs(
    session: DbSessionDep,
    target_id: str,
    cursor: CursorParam = None,
    limit: LimitParam = DEFAULT_PAGE,
) -> BackupRuns:
    """What a target did, newest first: backups, checks, clean-ups and restore steps, each with its served
    sentence and color. Paged by `cursor`; 404 for an unknown target."""
    try:
        return await targets.list_runs(session, target_id, cursor, limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@global_router.get(
    '/backup/targets/{target_id}/restore_points', response_model=RestorePoints, tags=[TAG]
)
async def list_restore_points(
    session: DbSessionDep,
    target_id: str,
    cursor: CursorParam = None,
    limit: LimitParam = DEFAULT_PAGE,
) -> RestorePoints:
    """The copies of a target a restore can go back to, newest first, each with the phrase a person types to
    confirm, an estimate of the minutes it takes, and what changed in the library since. Paged by `cursor`."""
    try:
        return await targets.list_restore_points(session, target_id, cursor, limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@global_router.post(
    '/backup/targets/{target_id}/run', response_model=JobRefWire, status_code=202, tags=[TAG]
)
async def run_backup_now(
    session: DbSessionDep, target_id: str, _job_key: JobStartKey = None
) -> JobRefWire:
    """Back up this target now, as a job. While a backup job already runs, the answer is that job."""
    return await targets.start_run(session, target_id)


@global_router.post(
    '/backup/targets/{target_id}/verify', response_model=JobRefWire, status_code=202, tags=[TAG]
)
async def verify_backup_now(
    session: DbSessionDep, target_id: str, body: BackupVerifyRequest, _job_key: JobStartKey = None
) -> JobRefWire:
    """Check a backup; `run_id` names it, `null` is the newest. `mode` `restore` (the default) restores it on a
    scratch server and counts what came back; `check` reads the repository's data, the same share as the
    scheduled check, and restores nothing. The answer is the job. 404 for an unknown place or backup; 409 while
    another backup job is running; 422 for any other `mode`."""
    return await verify.start_verify(session, target_id, body)


@global_router.post('/backup/restore', response_model=JobRefWire, status_code=202, tags=[TAG])
async def start_restore(
    session: DbSessionDep, body: RestoreRequest, _job_key: JobStartKey = None
) -> JobRefWire:
    """Restore the library to a restore point, as a job: it prepares a copy beside the live library while the
    app is read-only, then switches to it. 422 when `confirm` is not the point's served phrase; 404 for an
    unknown target or point; 409 while another backup job runs. A refusal found by the job (a restore under way,
    a library still kept from the last restore, a paused backup queue) fails the job with its served sentence."""
    return await restore.start_restore(session, body.target_id, body.run_id, body.confirm)


@global_router.post('/backup/restore/undo', response_model=JobRefWire, status_code=202, tags=[TAG])
async def undo_restore(session: DbSessionDep, _job_key: JobStartKey = None) -> JobRefWire:
    """Put the library back as it was before the last restore, as a job: the app turns read-only and the kept
    library is switched back in; the restored one is removed. 404 when no library is kept; 409 while another
    backup job runs. A restore under way fails the job with its served sentence."""
    return await finish.start_finish(session, 'undo')


@global_router.post(
    '/backup/restore/discard_previous', response_model=JobRefWire, status_code=202, tags=[TAG]
)
async def discard_previous_library(
    session: DbSessionDep, _job_key: JobStartKey = None
) -> JobRefWire:
    """Free the space of the library kept from before the last restore, as a job; the restore can no longer be
    undone. 404 when no library is kept; 409 while another backup job runs."""
    return await finish.start_finish(session, 'discard_previous')
