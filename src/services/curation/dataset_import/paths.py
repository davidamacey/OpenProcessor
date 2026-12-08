"""The one path policy for everything a dataset names.

A dataset is untrusted input: ``data.yaml`` entries, list-file lines,
COCO ``file_name`` values, OpenProcessor-export stems and archive members
are all attacker-controlled strings that become filesystem paths. Every
reader resolves them through the two functions here, so there is exactly
one place that decides what a dataset may reach:

* :func:`resolve_ref`: a *relative* reference (a COCO ``file_name``, an
  export stem, an archive member) must stay inside its base directory
  after symlinks are resolved.
* :func:`dataset_path_guard`: an *absolute* path (a source root, a
  ``data.yaml`` ``path:``, a list-file line) must, after symlinks are
  resolved, sit under a configured source root, the project's upload
  root, or the export root of any project of this deployment
  (read-only: exports are server-written).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from src.config.projects import is_project_export_path
from src.config.storage import store_is_bucket
from src.services.curation.export_fetch import downloaded_export
from src.services.curation.export_support import ExportNotFoundError, exports_key, resolve_export
from src.services.projects.registry import get_project_registry


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.schemas.curation.exports import ExportSourceRef
    from src.services.curation.dataset_import.options import DatasetSource


PathGuard = Callable[[Path], bool]


class DatasetPathNotAllowedError(Exception):
    """A dataset root (or a path it names) is outside the allowed roots."""


def resolve_ref(base: Path, ref: str) -> Path | None:
    """Resolve ``ref`` under ``base`` and return the resolved path, or
    ``None`` when it escapes ``base`` (``..`` segments, an absolute
    reference, a NUL byte, or a symlink whose target is outside).

    The result is compared against the *resolved* base, so a symlinked
    dataset directory still works while a symlinked member pointing out of
    it does not.
    """
    if not ref or '\x00' in ref:
        return None
    normalized = ref.replace('\\', '/')
    if normalized.startswith(('/', '~')):
        return None
    try:
        base_resolved = base.resolve()
        candidate = (base_resolved / normalized).resolve()
        candidate.relative_to(base_resolved)
    except (OSError, ValueError, RuntimeError):
        return None
    return candidate


def source_root(source: DatasetSource) -> Path:
    """The folder a dataset source names: the typed path, or the export's folder under the store.

    An export of another project is readable (an export is importable into another project) when
    its owner is ``active`` or ``archived``; any other owner, or a ref that is no export there,
    is :class:`~src.services.curation.export_support.ExportNotFoundError`. Blocking file checks:
    run it off the event loop.
    """
    if source.export is None:
        assert source.path is not None  # nosec B101 - DatasetSource requires one of the two
        return Path(source.path)
    return resolve_export(source.export, project_key=_owner_key(source.export, source))


def _owner_key(ref: ExportSourceRef, source: DatasetSource) -> int:
    owner = get_project_registry().get(ref.project)
    if owner is None or owner.status not in {'active', 'archived'} or owner.lock_key is None:
        raise ExportNotFoundError(source_label(source))
    return owner.lock_key


def source_store_key(source: DatasetSource) -> str | None:
    """The store key of the export a source names, when the store is a bucket; ``None`` for a typed
    path and for a folder store (an export there is a folder). Builds the key only: whether the
    export exists is :func:`source_root`'s answer."""
    if source.export is None or not store_is_bucket():
        return None
    ref = source.export
    names = (ref.export_name,) if ref.profile_name is None else (ref.profile_name, ref.export_name)
    return exports_key(*names, project_key=_owner_key(ref, source))


@asynccontextmanager
async def local_source(source: DatasetSource, *, owner: str) -> AsyncIterator[Path | None]:
    """The local copy of the dataset ``source`` for the block; ``None`` when it needs none.

    Only an export of a bucket is copied: the whole export is downloaded into the scratch folder
    named ``owner`` (a job owns its folder, a preview its own) after a free-space check, and the
    folder is removed when the block ends, whatever way it ends. A typed path and a folder store's
    export are read in place.

    Raises:
        ExportNotFoundError: the project or the export is not there.
        ScratchSpaceError: the scratch volume lacks the room for the export.
    """
    key = source_store_key(source)
    if key is None:
        yield None
        return
    await asyncio.to_thread(source_root, source)
    async with downloaded_export(key, owner=owner) as folder:
        yield folder


def allow_under(guard: PathGuard, folder: Path) -> PathGuard:
    """``guard``, widened to also accept a path that, symlinks resolved, lies under ``folder`` (the
    scratch folder this run downloaded a dataset into)."""
    base = folder.resolve()

    def widened(path: Path) -> bool:
        try:
            path.resolve().relative_to(base)
        except (OSError, RuntimeError, ValueError):
            return guard(path)
        return True

    return widened


def source_label(source: DatasetSource) -> str:
    """What an import records as its source: the typed path, or ``export:<project>/<profile or
    '-'>/<export>``; never the folder the server resolved."""
    if source.export is None:
        return str(source.path)
    ref = source.export
    return f'export:{ref.project}/{ref.profile_name or "-"}/{ref.export_name}'


def dataset_path_guard(*extra_roots: Path | None) -> PathGuard:
    """A guard accepting a path whose symlink-resolved form is servable
    (:func:`~src.services.curation.image_serving.is_servable_image_path`),
    lies under an export root of any project of this deployment
    (:func:`~src.config.projects.is_project_export_path`: an export is
    importable into another project), or lies under one of ``extra_roots``."""
    from src.services.curation.image_serving import is_servable_image_path

    roots = [r.resolve() for r in extra_roots if r is not None]

    def guard(path: Path) -> bool:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            return False
        if is_servable_image_path(str(resolved)) or is_project_export_path(resolved):
            return True
        for root in roots:
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            return True
        return False

    return guard


__all__ = [
    'DatasetPathNotAllowedError',
    'PathGuard',
    'allow_under',
    'dataset_path_guard',
    'local_source',
    'resolve_ref',
    'source_label',
    'source_root',
    'source_store_key',
]
