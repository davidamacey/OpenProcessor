"""Curation router sub-module: the backup page's routes (chapter 11). They belong to no project: one install has
one set of backup targets, registered on the projects ``global_router`` under ``/curation``.

``GET /backup`` serves every target with its state, the kept database and the maintenance state;
``PATCH /backup/targets/{target_id}`` changes a target's schedule, retention and includes. A target is made, and
its credentials set, only by the server's command line. Thin adapters over :mod:`src.services.backup.targets`.
"""

from __future__ import annotations

from src.core.db_session import DbSessionDep
from src.routers.curation.projects import global_router
from src.schemas.curation.backup import (
    BackupOverview,
    BackupTarget,
    BackupTargetPatch,
    MaintenanceState,
)
from src.services.backup import targets


TAG = 'Backup'


def current_maintenance() -> MaintenanceState:
    """The maintenance state the overview carries (the one place the maintenance reader is joined)."""
    return MaintenanceState()


@global_router.get('/backup', response_model=BackupOverview, tags=[TAG])
async def get_backup(session: DbSessionDep) -> BackupOverview:
    """Every backup target with its served state and colour, what it copies and leaves out, its last run,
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
