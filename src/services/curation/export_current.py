"""How a finished export reaches its readers: the upload of a build and the ``current`` pointer.

An export is built in a local folder (``export_path``): its own place in a local store, a scratch
folder with a bucket store. With a bucket the finished folder is sent once under its prefix
(:func:`publish_export`) and the scratch copy is removed (:func:`discard_build`); ``current`` is
then the small object ``<link key>.json``. On a local store ``current`` stays a symlink. Every
reader of "the current export" goes through :func:`read_current`.
"""

from __future__ import annotations

import contextlib
import json
from typing import TYPE_CHECKING

from src.clients.s3_client import ObjectStoreError
from src.clients.storage.scratch import remove_inside
from src.core.logging import get_logger
from src.domain.storage_keys import STORE_ROOT
from src.services.curation.export_support import (
    atomic_symlink_flip,
    export_path,
    export_store,
    exports_key,
)


if TYPE_CHECKING:
    from pathlib import Path

    from src.clients.storage.roots import RootedStore


logger = get_logger(__name__)

POINTER_SUFFIX = '.json'
MANIFEST = 'manifest.json'


def _pointer_key(link_key: str) -> str:
    return f'{link_key}{POINTER_SUFFIX}'


def _folder_key(link_key: str, name: str) -> str:
    return f'{link_key.rpartition("/")[0]}/{name}'


def _safe_name(name: object, link_key: str) -> str:
    if not isinstance(name, str) or not name or name in {'.', '..'} or '/' in name or '\\' in name:
        raise ValueError(f'the current pointer of {link_key!r} names no export folder: {name!r}')
    return name


def flip_current(store: RootedStore, link_key: str, target_name: str) -> None:
    """Make ``target_name`` (a folder next to ``link_key``) the current export. A local store
    flips the symlink atomically; a bucket gets the pointer object, written whole by one request,
    which is the last act of an export."""
    _safe_name(target_name, link_key)
    if store.remote(STORE_ROOT):
        body = json.dumps({'target': target_name}).encode('utf-8')
        store.write_atomic(_pointer_key(link_key), body)
        return
    atomic_symlink_flip(
        store.local_path_for(link_key, write=True),
        store.local_path_for(_folder_key(link_key, target_name), write=True),
    )


def read_current(store: RootedStore, link_key: str) -> str | None:
    """The folder name the current export of ``link_key`` points at; ``None`` when none was made.

    Raises ``ValueError`` for a pointer that is not ``{"target": "<folder name>"}``: a damaged
    pointer is never read as "no export".
    """
    if store.remote(STORE_ROOT):
        try:
            with store.open_read(_pointer_key(link_key)) as handle:
                document = json.load(handle)
        except FileNotFoundError:
            return None
        except json.JSONDecodeError as exc:
            raise ValueError(f'the current pointer of {link_key!r} is not JSON') from exc
        target = document.get('target') if isinstance(document, dict) else None
        return _safe_name(target, link_key)
    link = store.local_path_for(link_key)
    if not (link.is_symlink() or link.exists()):
        return None
    return link.resolve().name


def settle_current(store: RootedStore, link_key: str, target_name: str, *, complete: bool) -> None:
    """The last act of an export. A complete one becomes current. One with missing pictures never
    does: built under the current export's own name (whose files it has just replaced), it takes
    the pointer away instead, so a training never reads it by default."""
    if complete:
        flip_current(store, link_key, target_name)
    elif read_current(store, link_key) == target_name:
        if store.remote(STORE_ROOT):
            store.delete_prefix(_pointer_key(link_key))
        else:
            store.local_path_for(link_key, write=True).unlink()


def current_folder(link_key: str) -> Path:
    """The folder of the current export of ``link_key``: its place in a local store (links
    resolved), with a bucket the logical scratch path ``<export root>/<name>`` that a reader
    downloads to. ``FileNotFoundError`` when none was made."""
    store = export_store()
    target = read_current(store, link_key)
    if target is None:
        raise FileNotFoundError(f'no current export at {link_key!r}')
    folder = export_path(_folder_key(link_key, target))
    return folder if store.remote(STORE_ROOT) else folder.resolve()


class ArtifactMissingError(LookupError):
    """The current export exists but holds no such file."""

    def __init__(self, export_name: str) -> None:
        super().__init__(export_name)
        self.export_name = export_name


def current_artifact_key(artifact: str) -> str:
    """The store key of ``artifact`` in the bound project's current multi-class export, which a
    route names to the front. ``artifact`` is a name the caller already checked against its
    whitelist. Blocking (a store request): async callers use ``asyncio.to_thread``.

    Raises:
        FileNotFoundError: no current export was made yet.
        ArtifactMissingError: the export has no such object.
    """
    store = export_store()
    target = read_current(store, exports_key('current'))
    if target is None:
        raise FileNotFoundError('no current export')
    key = exports_key(target, artifact)
    if not store.exists(key):
        raise ArtifactMissingError(target)
    return key


def publish_export(folder: Path, key: str, *, replace: bool) -> None:
    """With a bucket, send the finished ``folder`` under ``key``, manifest last. ``replace`` (a
    name the person chose) first deletes what the bucket already holds under it, so the bucket copy
    equals the folder. A failed upload deletes what was sent, best effort, and raises. A local
    store has nothing to send: the folder is already where it lives."""
    store = export_store()
    if not store.remote(STORE_ROOT):
        return
    if replace:
        store.delete_prefix(key)
    try:
        store.put_tree(folder, key, last=MANIFEST)
    except BaseException:
        with contextlib.suppress(OSError, ObjectStoreError):
            store.delete_prefix(key)
        raise


def discard_build(folder: Path) -> None:
    """With a bucket, remove the scratch folder of a build, finished or failed. Nothing for a local
    store."""
    if export_store().remote(STORE_ROOT):
        remove_inside(folder)


__all__ = [
    'ArtifactMissingError',
    'current_artifact_key',
    'current_folder',
    'discard_build',
    'flip_current',
    'publish_export',
    'read_current',
    'settle_current',
]
