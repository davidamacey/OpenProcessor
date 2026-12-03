"""The storage bars: how much room photos, videos, Live clips and each kind of derived file take, per place.

The statistics job (``statistics.run_statistics_job``) measures; ``GET {L}/storage`` serves what it kept and
never walks, lists or asks a disk anything (``get_storage`` reads the one snapshot row).

* **Originals** (photos, videos, Live clips) come from the library's own rows (``library_storage_use``),
  grouped by where each file lies: the store (``store``) or a watched folder (``folder:<root name>``).
  A path alone cannot tell a photo from a video, the rows can.
* **Derived files** are measured by a walk of the library's derived folder in the store
  (``projects/<key>/derived/<folder>``), one folder at a time: a local store is walked with ``os.scandir``,
  a bucket is read from its listing (``RootedStore.tree_size``). The walk has a time budget; a folder it
  could not finish keeps its last figure and the next run starts there (``resume_from``), so a store of
  500,000 photos is measured over several runs instead of failing one. A folder with no bar (crops, RAW
  previews, snapshots ...) counts as used space, not as a bar. The ``video`` folder is one bar, prepared
  versions and the kept stills together; the storyboard and render bars have no folder to read yet, so a lane
  that writes them adds its folder to ``DERIVED_BAR``.
* **Free space** is ``os.statvfs`` of a local root (``f_bavail * f_frsize``); a bucket's is not known. It is
  host information: only an administrator is served it.

The snapshot part (``body['storage']``)::

    {'roots': [{'root_id', 'kind', 'originals': {kind: bytes}, 'derived': {folder: bytes},
                'free_bytes'}], 'resume_from': folder or None}
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import time
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import library_statistics as stats_repo, library_storage_use as repo
from src.db.repos.projects import get_by_id
from src.db.session import project_tx
from src.domain import derived_keys, video_words
from src.domain.cleanup_words import size_words
from src.domain.storage_keys import STORE_ROOT, make_key
from src.schemas.curation.library_storage import MAX_ROOTS, StorageBar, StorageRoot, StorageUse


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.storage.roots import RootedStore
    from src.config.storage import StorageRootPaths

#: The derived folder of the store to the bar it is counted in.
DERIVED_BAR: Final = {
    'thumbs': 'thumbnails',
    'video': 'prepared_videos',
    'exports': 'exports',
}
#: How long one run walks before it keeps what it has and resumes at the folder it stopped in (the job's
#: soft limit is 15 minutes).
WALK_BUDGET_S: Final = 8 * 60
STORE_ID: Final = 'store'
FOLDER_ID: Final = 'folder:'


class Inputs(NamedTuple):
    """What the job reads from the database before it walks."""

    rows: list[repo.OriginalBytes]
    previous: dict[str, Any] | None
    project_key: int


# --- the walk ------------------------------------------------------------------------------------


def tree_bytes(root: Path, deadline: float, clock: Callable[[], float]) -> int | None:
    """The bytes of every file under ``root`` (a symlink is not followed); 0 for a folder that is gone.
    ``None`` when ``clock()`` reached ``deadline`` first: no figure is better than a partial one."""
    total = 0
    pending = [root]
    while pending:
        if clock() >= deadline:
            return None
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(entry.path)  # type: ignore[arg-type]
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
        except FileNotFoundError:
            continue
    return total


def _folder_bytes(
    rooted: RootedStore, prefix: str, deadline: float, clock: Callable[[], float]
) -> int | None:
    if rooted.remote(STORE_ROOT):
        return rooted.tree_size(prefix)
    return tree_bytes(rooted.local_path_for(prefix), deadline, clock)


def walk_derived(
    rooted: RootedStore,
    project_key: int,
    previous: dict[str, int],
    resume_from: str | None,
    deadline: float,
    clock: Callable[[], float],
) -> tuple[dict[str, int], str | None]:
    """Bytes per derived folder of the project, and the folder the next run starts at (``None``: all done).
    The walk starts at ``resume_from``; a folder it did not finish keeps its figure in ``previous``."""
    base = make_key(STORE_ROOT, *derived_keys.derived_dir(project_key).split('/'))
    names = rooted.list_folders(base)
    start = names.index(resume_from) if resume_from in names else 0
    found = {name: previous.get(name, 0) for name in names}
    for name in (*names[start:], *names[:start]):
        size = (
            None
            if clock() >= deadline
            else _folder_bytes(rooted, f'{base}/{name}', deadline, clock)
        )
        if size is None:
            return found, name
        found[name] = size
    return found, None


def free_bytes(path: Path | None) -> int | None:
    """The bytes a program may still write on the disk of ``path``; ``None`` when it cannot be read."""
    if path is None:
        return None
    try:
        stat = os.statvfs(path)
    except OSError:
        return None
    return stat.f_bavail * stat.f_frsize


def originals_by_root(rows: list[repo.OriginalBytes]) -> dict[str, dict[str, int]]:
    """Bytes of originals by root (``store`` or ``folder:<name>``) and kind; other places hold no original
    the product counts."""
    found: dict[str, dict[str, int]] = {}
    for row in rows:
        if row.area == 'store':
            root = STORE_ID
        elif row.area == 'source' and row.name:
            root = f'{FOLDER_ID}{row.name}'
        else:
            continue
        kinds = found.setdefault(root, {})
        kinds[row.kind] = kinds.get(row.kind, 0) + row.bytes
    return found


def previous_walk(body: dict[str, Any] | None) -> tuple[dict[str, int], str | None]:
    """The derived figures and the resume point of the last snapshot (none before the first)."""
    storage = (body or {}).get('storage') or {}
    for root in storage.get('roots', []):
        if root.get('root_id') == STORE_ID:
            return dict(root.get('derived', {})), storage.get('resume_from')
    return {}, storage.get('resume_from')


def measure(
    inputs: Inputs,
    rooted: RootedStore,
    paths: StorageRootPaths,
    *,
    budget_s: float = WALK_BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """The storage part of the snapshot. Blocking: the job runs it in a thread, outside any session."""
    originals = originals_by_root(inputs.rows)
    has_store = paths.store is not None or paths.s3 is not None
    roots: list[dict[str, Any]] = []
    resume: str | None = None
    if has_store or STORE_ID in originals:
        derived: dict[str, int] = {}
        if has_store:
            before, at = previous_walk(inputs.previous)
            derived, resume = walk_derived(
                rooted, inputs.project_key, before, at, clock() + budget_s, clock
            )
        roots.append(
            {
                'root_id': STORE_ID,
                'kind': 'bucket' if paths.s3 is not None else 'local',
                'originals': originals.get(STORE_ID, {}),
                'derived': derived,
                'free_bytes': free_bytes(paths.store),
            }
        )
    for root_id in sorted(r for r in originals if r.startswith(FOLDER_ID)):
        folder = paths.source_roots.get(root_id.removeprefix(FOLDER_ID))
        roots.append(
            {
                'root_id': root_id,
                'kind': 'local',
                'originals': originals[root_id],
                'derived': {},
                'free_bytes': free_bytes(folder),
            }
        )
    return {'roots': roots, 'resume_from': resume}


def open_store() -> tuple[RootedStore, StorageRootPaths]:
    """The store and the folders of this deployment, as the job reads them."""
    paths = storage_root_paths()
    return build_rooted_store(paths), paths


async def read_inputs(session: AsyncSession, project: uuid.UUID) -> Inputs:
    """What the walk needs from the database: the originals' bytes, the last snapshot, the project key."""
    rows = await repo.originals_bytes(session, project)
    snapshot = await stats_repo.read_snapshot(session, project)
    record = await get_by_id(session, project)
    if record is None:
        msg = f'project {project} is gone'
        raise LookupError(msg)
    return Inputs(rows, None if snapshot is None else snapshot.body, record.lock_key)


async def measure_in_thread(inputs: Inputs) -> dict[str, Any]:
    """:func:`measure` on the blocking pool, with the store of this deployment."""
    rooted, paths = open_store()
    return await asyncio.to_thread(measure, inputs, rooted, paths)


# --- what the route serves -----------------------------------------------------------------------


def _bars(root: dict[str, Any], used: int) -> list[StorageBar]:
    sizes: dict[str, int] = dict(root.get('originals', {}))
    for folder, size in root.get('derived', {}).items():
        kind = DERIVED_BAR.get(folder)
        if kind is not None:
            sizes[kind] = sizes.get(kind, 0) + size
    ranked = sorted(((k, n) for k, n in sizes.items() if n > 0), key=lambda kn: (-kn[1], kn[0]))
    return [
        StorageBar(
            kind=kind,
            label=video_words.STORAGE_KIND_WORDS[kind],
            size_bytes=size,
            size_words=size_words(size),
            share=min(1.0, round(size / used, 4)) if used else 0.0,
        )
        for kind, size in ranked
    ]


def _free(root: dict[str, Any], *, show_free: bool) -> tuple[int | None, str]:
    words = video_words.STORAGE_FREE_WORDS
    if root['kind'] == 'bucket':
        return None, words['bucket']
    if not show_free:
        return None, words['not_shown']
    free = root.get('free_bytes')
    if free is None:
        return None, words['unreadable']
    return free, words['free'].format(size=size_words(free))


def _root(root: dict[str, Any], *, show_free: bool) -> StorageRoot:
    used = sum(root.get('originals', {}).values()) + sum(root.get('derived', {}).values())
    free, free_words = _free(root, show_free=show_free)
    root_id = root['root_id']
    label = (
        video_words.STORAGE_STORE_LABEL
        if root_id == STORE_ID
        else video_words.STORAGE_FOLDER_LABEL.format(name=root_id.removeprefix(FOLDER_ID))
    )
    return StorageRoot(
        root_id=root_id,
        label=label,
        kind=root['kind'],
        kind_words=video_words.STORAGE_ROOT_WORDS[root['kind']],
        bars=_bars(root, used),
        used_bytes=used,
        used_words=size_words(used),
        free_bytes=free,
        free_words=free_words,
    )


def serve(
    body: dict[str, Any] | None, computed_at: dt.datetime | None, *, show_free: bool
) -> StorageUse:
    """The wire answer from a snapshot body (``None`` or one made before the storage part: the served
    "not counted yet" note)."""
    storage = (body or {}).get('storage')
    if storage is None or computed_at is None:
        return StorageUse(roots=[], snapshot_at=None, note=video_words.STORAGE_NOT_COUNTED_WORDS)
    roots = [_root(r, show_free=show_free) for r in storage['roots'][:MAX_ROOTS]]
    at = computed_at.astimezone(dt.UTC).isoformat().replace('+00:00', 'Z')
    return StorageUse(roots=roots, snapshot_at=at, note='')


async def get_storage(session: AsyncSession, project: uuid.UUID, *, show_free: bool) -> StorageUse:
    """``GET {L}/storage``: the last snapshot's storage part. A request never measures."""
    async with project_tx(session, project):
        snapshot = await stats_repo.read_snapshot(session, project)
    if snapshot is None:
        return serve(None, None, show_free=show_free)
    return serve(snapshot.body, snapshot.computed_at, show_free=show_free)
