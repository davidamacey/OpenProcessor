"""The one reader of an export's ``manifest.json``, whatever the store is.

A local store keeps the export as a folder: the manifest is the file in it. A bucket keeps only the
finished export's objects, so the manifest is read as the object ``<export>/manifest.json`` through
the store, never from a scratch folder (which holds nothing once the export was uploaded) and never
by downloading the export. Every screen and job that needs a manifest of an export calls
:func:`read_export_manifest_of`; training's preflight reads the manifest of a local copy it
downloaded itself with :func:`read_manifest_file`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from src.config.storage import store_is_bucket
from src.services.curation.export_fetch import export_name_of
from src.services.curation.export_support import export_store, exports_key


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

MANIFEST_NAME = 'manifest.json'


class ExportManifestUnreadableError(ValueError):
    """An export's ``manifest.json`` exists but cannot be read as a JSON object."""


def _as_object(parse: Callable[[], Any]) -> dict[str, Any]:
    try:
        manifest = parse()
    except (OSError, ValueError) as exc:
        msg = f'{MANIFEST_NAME} in the export is unreadable: {exc}'
        raise ExportManifestUnreadableError(msg) from exc
    if not isinstance(manifest, dict):
        msg = f'{MANIFEST_NAME} in the export is not a JSON object'
        raise ExportManifestUnreadableError(msg)
    return manifest


def read_manifest_file(folder: Path) -> dict[str, Any] | None:
    """The manifest of the export in the local ``folder``; ``None`` when it holds none.

    Raises:
        ExportManifestUnreadableError: the file is there but is not a JSON object.
    """
    path = folder / MANIFEST_NAME
    if not path.is_file():
        return None
    return _as_object(lambda: json.loads(path.read_text(encoding='utf-8')))


def read_export_manifest_of(folder: Path) -> dict[str, Any] | None:
    """The manifest of the export ``folder`` of the bound project (a path from
    :func:`~src.services.curation.export_support.resolve_export` or ``current_folder``); ``None``
    when the export holds none. A bucket answers from its manifest object. Blocking (a file or a
    store request): async callers use ``asyncio.to_thread``.

    Raises:
        ExportManifestUnreadableError: the manifest is there but is not a JSON object.
    """
    if not store_is_bucket():
        return read_manifest_file(folder)
    key = exports_key(*export_name_of(folder).split('/'), MANIFEST_NAME)
    try:
        with export_store().open_read(key) as handle:
            return _as_object(lambda: json.load(handle))
    except FileNotFoundError:
        return None
