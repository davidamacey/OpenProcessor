"""The reconcile: the repository is the truth of which restore points exist; ``backup_runs`` is its served index.

``restic snapshots --json --tag op`` is read after every prune and after every restore (a restored database does
not know the runs made after its dump). The snapshots are grouped by their ``run:<id>`` tag. A run is a restore
point when it holds a dump (``db``) and its last file pass, known by the manifest folder among its paths and not
by its time (a host's clock can step back inside a run); a run without that pass is not, and neither is a run marked ``failed`` (:mod:`runs` writes the marker when a
run fails after its last pass started: its own row may not be in this database). A point the index lacks is added by the unique ``(target_key,
db_snapshot)`` (statement R4, ``ON CONFLICT DO NOTHING``); a run row whose dump is no longer in the repository gets
``forgotten_at`` (retention removed it). A row that already exists keeps its status: a failed run's snapshots are
recorded on its failed row, so they never become a point. The one exception is a row still ``running`` with no
snapshot whose run the repository holds completely (its ``run:<id>`` tag): its worker stopped, or the database
dropped, between the last file pass and the row's end, so that row is closed as the point it is. (A restored
database holds no such row: the post-restore step deletes the run its dump was taken in.)

Called by the prune after ``forget``, by the restore after the swap and by a backup run before it fails the rows a
stopped run left. The listing is a restic call and holds no
session; the database work opens its own deployment transaction.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.clients.restic import DUMP_TAG
from src.clients.storage.scratch import JOBS_DIR
from src.db.repos import backup_runs as runs_repo
from src.db.session import async_session_factory, deployment_tx
from src.domain.wire_ids import parse_dashed
from src.services.backup.manifest import MANIFEST_FOLDER


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from src.clients.restic import Snapshot

SNAPSHOTS_TIMEOUT_S: Final = 600.0
RUN_TAG: Final = 'run:'
FAILED_TAG: Final = 'failed'
"""The tag of the marker snapshot of a failed run."""
_REASON = 'backup reconcile: the repository decides which restore points exist'


class Lister(Protocol):
    """The part of :class:`src.clients.restic.ResticClient` the reconcile calls."""

    def snapshots(self, *, timeout_s: float, tags: Sequence[str] = ()) -> list[Snapshot]: ...


@dataclass(frozen=True)
class RepositoryPoint:
    """A run the repository holds completely."""

    run_id: uuid.UUID
    db_snapshot: str
    files_snapshots: tuple[str, ...]
    started_at: dt.datetime
    finished_at: dt.datetime


@dataclass(frozen=True)
class Reconciled:
    added: int
    forgotten: int


def run_id_of(snapshot: Snapshot) -> uuid.UUID | None:
    for tag in snapshot.tags:
        if tag.startswith(RUN_TAG):
            return parse_dashed(tag.removeprefix(RUN_TAG))
    return None


def manifest_folders(snapshot: Snapshot) -> list[str]:
    """The manifest folders among a snapshot's paths: a run's last file pass has one, its first none. Known by the
    whole tail ``jobs/<job id>/manifest`` (the job's scratch folder), so a person's source folder of that name is not one."""
    return [p for p in snapshot.paths if _is_manifest_folder(PurePosixPath(p).parts[-3:])]


def _is_manifest_folder(tail: tuple[str, ...]) -> bool:
    return (
        len(tail) == 3
        and tail[0] == JOBS_DIR
        and tail[2] == MANIFEST_FOLDER
        and parse_dashed(tail[1]) is not None
    )


def points_of(snapshots: Sequence[Snapshot]) -> tuple[list[RepositoryPoint], set[str]]:
    """The complete runs among ``snapshots`` that are not marked failed (oldest first), and the id of every dump
    the repository holds."""
    runs: dict[uuid.UUID, list[Snapshot]] = {}
    for snapshot in snapshots:
        run = run_id_of(snapshot)
        if run is not None:
            runs.setdefault(run, []).append(snapshot)
    present = {s.id for group in runs.values() for s in group if DUMP_TAG in s.tags}
    points = []
    for run, group in runs.items():
        dumps = [s for s in group if DUMP_TAG in s.tags]
        if not dumps or any(FAILED_TAG in s.tags for s in group):
            continue
        dump = dumps[0]
        files = sorted(
            (s for s in group if 'files' in s.tags),
            key=lambda s: (bool(manifest_folders(s)), s.time),  # the last pass last
        )
        if not files or not manifest_folders(files[-1]):
            continue
        times = [s.time for s in group]
        points.append(
            RepositoryPoint(
                run_id=run,
                db_snapshot=dump.id,
                files_snapshots=tuple(s.id for s in files),
                started_at=min(times),
                finished_at=max(times),
            )
        )
    return sorted(points, key=lambda p: p.started_at), present


def _document(point: RepositoryPoint) -> dict[str, Any]:
    return {
        'run_id': str(point.run_id),
        'started_at': point.started_at.isoformat(),
        'finished_at': point.finished_at.isoformat(),
        'db_snapshot': point.db_snapshot,
        'files_snapshots': list(point.files_snapshots),
    }


async def read_points(client: Lister) -> tuple[list[RepositoryPoint], set[str]]:
    """List the repository's snapshots (a failure is raised, never read as an empty repository)."""
    snapshots = await asyncio.to_thread(
        client.snapshots, timeout_s=SNAPSHOTS_TIMEOUT_S, tags=['op']
    )
    return points_of(snapshots)


async def reconcile(client: Lister, target_key: int) -> Reconciled:
    """Bring ``backup_runs`` of the target in line with the repository.

    Raises:
        ResticError: the repository cannot be listed; nothing is changed.
    """
    points, present = await read_points(client)
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        added = await runs_repo.insert_missing_points(
            session, target_key, [_document(p) for p in points]
        )
        forgotten = await runs_repo.mark_forgotten(session, target_key, sorted(present))
    return Reconciled(added=added, forgotten=forgotten)
