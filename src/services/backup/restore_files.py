"""Step 9 of the restore: put back the files the restored library names and this server lacks.

Chapter 11, ``INTERFACE.md`` section 6 ("Restore", step 9) and card L-RS step 4. The database now carries the
restore point's library; its files must match it, and nothing already on disk is touched:

- **Uploaded originals.** Every original the restored database names is asked of the store itself, by this worker
  (:func:`store_presence`, local folder or bucket alike: :func:`verify.originals_presence`), never through the
  front: the offline restore (``./openprocessor backup restore --offline``) has stopped it, and the route's
  restore holds it in maintenance. For a local store, the missing ones are restored from the point's file
  snapshots in place.
- **State files and promoted models.** The state folders a run copies (``projects/``, ``training_runs/``) and the
  folder of every live promotion are restored the same way: a file already there is kept, a missing one comes back.
  The database names these through many tables (dataset imports, workspace uploads, training runs by their artifact
  prefix) and the run copied them as whole folders, so they are put back as folders.

Every restore is ``restic restore --overwrite never --include-file <list>`` with the target ``/`` (the snapshots
hold absolute paths), reading the point's file snapshots newest first, so each path comes from the newest one that
holds it (restic, "Restoring from a snapshot"). An original still missing afterwards is in no snapshot of the run
(a bucket store, a target that does not copy originals, or a photo erased while the run read the files): it is
listed in the restore's row, and the health report finds it too.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.clients.storage.scratch import ScratchFolder
from src.config.database import DatabaseSettings
from src.config.storage import storage_root_paths
from src.core.logging import get_logger
from src.db.engine import run_with_engine
from src.db.repos import backup_runs as runs_repo, backup_targets as targets_repo
from src.db.session import async_session_factory, deployment_tx
from src.services.backup import dump_restore, reconcile, sources, targets, verify
from src.services.training import model_registry


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.clients.restic import ResticClient
    from src.clients.storage.roots import RootedStore
    from src.db.repos.backup_runs import RunRow
    from src.db.repos.backup_targets import TargetRow
    from src.domain.maintenance import RestoreJournal

logger = get_logger(__name__)

ROOT: Final = Path('/')
"""The restore target: the snapshots hold absolute paths, so restoring under ``/`` puts each file where it was."""
SNAPSHOTS_TIMEOUT_S: Final = 600.0
FILES_TIMEOUT_S: Final = 8 * 3600.0
"""The run's own bound for a file pass (``services/backup/runs.py``)."""
LISTED_AT_MOST: Final = 1000
"""The most missing originals named in the restore's row; the count is always exact."""
APPLICATION: Final = 'op-restore-files'
UNDO_KIND: Final = 'restore_undo'
"""The row kind of an undo (``BACKUP_RUN_KINDS``)."""
_REASON = 'restore: the files the restored library names'


class RestoreFilesError(RuntimeError):
    """The restored database does not hold what step 9 reads (the target, the restore's row or its point)."""


@dataclass(frozen=True)
class FilesWanted:
    """What step 9 restores, and the originals the store lacked before it."""

    paths: tuple[str, ...]
    missing_keys: tuple[str, ...]
    store_dir: Path | None
    """The local store folder; ``None`` for a bucket store, whose originals a restore cannot write."""


def wanted(
    missing_keys: Sequence[str],
    store_dir: Path | None,
    folders: Sequence[Path],
) -> FilesWanted:
    """The paths to restore: the missing originals of a local store, then the folders (state and models)."""
    originals = (
        [] if store_dir is None else [str(verify.store_path(store_dir, k)) for k in missing_keys]
    )
    return FilesWanted(
        paths=(*originals, *(str(f) for f in folders)),
        missing_keys=tuple(missing_keys),
        store_dir=store_dir,
    )


def still_missing(missing_keys: Sequence[str], store_dir: Path | None) -> list[str]:
    """The originals that are still not in a local store after the restore (all of them for a bucket store)."""
    if store_dir is None:
        return list(missing_keys)
    return [k for k in missing_keys if not verify.store_path(store_dir, k).is_file()]


def newest_first(client: ResticClient, point_run_id: str) -> list[str]:
    """The file snapshots of the point's run, newest first (the repository is the truth of what it holds). The last
    pass is known by its manifest folder, not by its time: a host's clock can step back inside a run."""
    found = client.snapshots(
        timeout_s=SNAPSHOTS_TIMEOUT_S, tags=['op', f'run:{point_run_id}', 'files']
    )
    ordered = sorted(
        found, key=lambda s: (bool(reconcile.manifest_folders(s)), s.time), reverse=True
    )
    return [s.id for s in ordered]


def put_back(
    client: ResticClient, snapshots: Sequence[str], want: FilesWanted, scratch: Path
) -> list[str]:
    """Restore ``want`` from ``snapshots`` in place; the originals still missing afterwards.

    Raises:
        ValueError: a path holds a character restic reads as a pattern.
        ResticError: a restore failed (the executor tries the step again).
    """
    if want.paths and snapshots:
        verify.restore_paths(
            client,
            snapshots,
            want.paths,
            target=ROOT,
            list_file=scratch / 'restore.list',
            timeout_s=FILES_TIMEOUT_S,
        )
    return still_missing(want.missing_keys, want.store_dir)


def store_presence(store: RootedStore) -> verify.Presence:
    """The presence question of :func:`verify.originals_presence`, answered by the store this worker holds.

    The keys are the ones the database holds (``store/projects/<n>/originals/..``), which the rooted store routes to
    the store folder or the bucket."""

    async def present(_project_key: int, keys: Sequence[str]) -> list[bool]:
        return await asyncio.to_thread(lambda: [store.exists(key) for key in keys])

    return present


def _local_store() -> Path | None:
    env = sources.source_env((), {})
    return None if env.bucket else env.store_dir


def _folders(promoted: Sequence[str]) -> list[Path]:
    env = sources.source_env(promoted, {})
    return [
        *(env.state_dir / name for name in sources.STATE_FOLDERS),
        *(env.models_dir / name for name in promoted),
    ]


async def _target_and_row(
    target_id: uuid.UUID, run_id: uuid.UUID
) -> tuple[TargetRow | None, RunRow | None]:
    """A backup place and the restore's row on it, in the database the settings name."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        target = await targets_repo.get_by_id(session, target_id)
        row = (
            None
            if target is None
            else await runs_repo.run_by_id(session, target.target_key, run_id)
        )
    return target, row


async def restore_detail(target_id: uuid.UUID, run_id: uuid.UUID) -> dict[str, Any] | None:
    """What a finished restore wrote on its row (the offline command says what it could not put back)."""
    _target, row = await _target_and_row(target_id, run_id)
    return None if row is None else row.detail


async def _point_and_client(journal: RestoreJournal) -> tuple[str, ResticClient] | None:
    """The point the restore brought back and its target's client; ``None`` for an undo, whose library is the one
    this server had before the restore (a restore writes no file away, so nothing is missing)."""
    target, row = await _target_and_row(uuid.UUID(journal.target_id), uuid.UUID(journal.run_id))
    if row is not None and row.kind == UNDO_KIND:
        return None
    point = (row.detail or {}).get('point') if row is not None else None
    if target is None or not point:
        raise RestoreFilesError(
            f'the restored database holds no restore {journal.run_id} to finish'
        )
    return str(point), targets.restic_client_for(target)


async def _restore_files(journal: RestoreJournal) -> None:
    found = await _point_and_client(journal)
    if found is None:
        return
    point, client = found
    settings = DatabaseSettings.from_env()
    presence = await verify.originals_presence(
        dump_restore.Server(settings, bootstrap_roles=False),
        settings.name,
        store_presence(build_rooted_store(storage_root_paths())),
    )
    promoted = [m.promotion.triton_model_name for m in await model_registry.all_live()]
    want = wanted(presence.missing, _local_store(), _folders(promoted))
    with ScratchFolder(f'restore-files-{journal.run_id}') as scratch:
        snapshots = await asyncio.to_thread(newest_first, client, point)
        lost = await asyncio.to_thread(put_back, client, snapshots, want, scratch.path)
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await runs_repo.add_restore_detail(
            session,
            uuid.UUID(journal.run_id),
            {
                'originals_put_back': len(want.missing_keys) - len(lost),
                'originals_not_in_copy': len(lost),
                'originals_not_in_copy_keys': lost[:LISTED_AT_MOST],
            },
        )
    logger.info(
        'restore_files_put_back',
        run_id=journal.run_id,
        missing=len(want.missing_keys),
        not_in_copy=len(lost),
    )


def restore_files(journal: RestoreJournal) -> None:
    """Step 9: put back the originals, state files and promoted models the restored library names and lacks."""
    asyncio.run(run_with_engine(_restore_files(journal), APPLICATION, one_shot=True))
