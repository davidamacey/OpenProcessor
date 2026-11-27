"""The files of the default project's exports, read where the store keeps them.

A folder store keeps them under the harness mount (``_record.exports_dir``) and ``current`` is a
symlink; a bucket store (both S3 overlays, ``_bucket.overlays_named``) keeps each export under the
prefix ``projects/<key>/derived/exports/<name>/`` of the store bucket and ``current`` is the object
``current.json`` = ``{"target": "<name>"}`` (``src/services/curation/export_current.py``). The tests
read the bytes the exporter wrote either way, never the response envelope alone.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ._bucket import STORE_BUCKET, object_bytes, overlays_named, project_prefix, store_client
from ._record import exports_dir
from ._s3_support import keys_under
from .conftest import PROJECT_SLUG


if TYPE_CHECKING:
    from pathlib import Path

CURRENT = 'current'


def _exports_prefix() -> str:
    return f'{project_prefix(PROJECT_SLUG)}derived/exports/'


def export_files(name: str) -> set[str]:
    """The paths of every file of export ``name``, relative to its folder (``labels/train/a.txt``);
    empty when there is no such export."""
    if overlays_named():
        prefix = f'{_exports_prefix()}{name}/'
        return {
            key.removeprefix(prefix) for key in keys_under(store_client(), STORE_BUCKET, prefix)
        }
    folder: Path = exports_dir() / name
    if not folder.is_dir():
        return set()
    return {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}


def export_bytes(name: str, relative: str) -> bytes:
    """The bytes of one file of export ``name``."""
    if overlays_named():
        return object_bytes(store_client(), f'{_exports_prefix()}{name}/{relative}')
    return (exports_dir() / name / relative).read_bytes()


def current_export() -> str | None:
    """The export ``current`` points at: the sibling name of the symlink on a folder store, the
    target of ``current.json`` in a bucket; ``None`` when no pointer of that kind exists."""
    if overlays_named():
        client = store_client()
        key = f'{_exports_prefix()}{CURRENT}.json'
        if key not in keys_under(client, STORE_BUCKET, key):
            return None
        target = json.loads(object_bytes(client, key))['target']
        return str(target)
    link = exports_dir() / CURRENT
    return link.readlink().as_posix() if link.is_symlink() else None
