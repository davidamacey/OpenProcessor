"""An export as local files, for code that reads a folder: the one place that downloads it from a bucket.

With a local store the export folder is already a folder and nothing is copied. With a bucket the
finished export lives only in the bucket, so a reader downloads what it needs into a scratch folder
that it owns (:class:`~src.clients.storage.scratch.ScratchFolder`) and that is removed when it is
done, success or failure. ``name`` is the path below the project's exports folder: ``<export name>``
or ``<profile name>/<export name>``.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from src.clients.storage.scratch import ScratchFolder, download_tree
from src.config.storage import store_is_bucket
from src.services.curation.export_support import export_path, export_store, exports_key


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

# The sub-folders a labels-only copy leaves out: the pictures are the bulk of an export.
LABELS_ONLY_SKIP = ('images',)


def export_name_of(folder: Path) -> str:
    """The name of an export folder of the bound project: its path below the exports folder.

    Raises:
        ValueError: ``folder`` is not below the bound project's exports folder.
    """
    root = export_path(exports_key())
    try:
        return Path(folder).relative_to(root).as_posix()
    except ValueError:
        raise ValueError(f'{str(folder)!r} is not an export folder of this project') from None


def fetch_export(name: str, dest: Path, labels_only: bool) -> Path:
    """The folder to read the export ``name`` of the bound project from.

    A local store answers the export's own folder and copies nothing. A bucket downloads the export
    into ``dest`` (a folder under the scratch root; ``labels_only`` leaves the pictures out) and
    answers ``dest``. Blocking: async callers use ``asyncio.to_thread``.

    Raises:
        FileNotFoundError: a bucket holds nothing under that name.
    """
    key = exports_key(*name.split('/'))
    store = export_store()
    if not store.remote('store'):
        return export_path(key)
    store.fetch_tree(key, dest, skip=LABELS_ONLY_SKIP if labels_only else ())
    return dest


@asynccontextmanager
async def downloaded_export(key: str, *, owner: str) -> AsyncIterator[Path]:
    """The whole export at the bucket ``key`` (of any project), pictures included, as a local folder
    for the block: downloaded into the scratch folder named ``owner`` after a free-space check, and
    removed when the block ends, whatever way it ends.

    Raises:
        ScratchSpaceError: the scratch volume lacks the room; nothing is downloaded.
        FileNotFoundError: the bucket holds nothing under ``key``.
    """
    scratch = await asyncio.to_thread(ScratchFolder, owner)
    try:
        await asyncio.to_thread(download_tree, export_store(), key, scratch.path)
        yield scratch.path
    finally:
        await asyncio.to_thread(scratch.remove)


@asynccontextmanager
async def readable_export(
    folder: str | None, *, owner: str, labels_only: bool
) -> AsyncIterator[str | None]:
    """The local folder of the export at ``folder`` (the logical path a run records) for the block.

    Unchanged with a local store (and for ``None``: no export). With a bucket the export is
    downloaded into the scratch folder named ``owner`` and that folder is removed when the block
    ends, whatever way it ends.
    """
    if folder is None or not store_is_bucket():
        yield folder
        return
    name = export_name_of(Path(folder))
    scratch = await asyncio.to_thread(ScratchFolder, owner)
    try:
        local = await asyncio.to_thread(fetch_export, name, scratch.path, labels_only)
        yield str(local)
    finally:
        await asyncio.to_thread(scratch.remove)
