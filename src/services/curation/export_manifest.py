"""The one reader of an export's small files (``manifest.json``, ``data.yaml``,
``class_registry.json``) and of its label listing, whatever the store is.

A local store keeps the export as a folder: these are the files in it. A bucket keeps only the
finished export's objects, so each is read as the object ``<export>/<file>`` through the store,
never from a scratch folder (which holds nothing once the export was uploaded) and never by
downloading the export. Every screen and job that needs a manifest of an export calls
:func:`read_export_manifest_of`; training's preflight reads the manifest of a local copy it
downloaded itself with :func:`read_manifest_file`. The class names and the registry id map go
through the bake-off's parsers (``scripts.curation.bakeoff.class_map``), one parser for a file and
an object.
"""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from scripts.curation.bakeoff import class_map
from src.config.storage import store_is_bucket
from src.services.curation.export_fetch import export_name_of
from src.services.curation.export_models import (
    CLASS_REGISTRY_FILENAME,
    DATA_YAML_FILENAME,
    MANIFEST_FILENAME,
)
from src.services.curation.export_support import export_store, exports_key


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class ExportManifestUnreadableError(ValueError):
    """An export's ``manifest.json`` exists but cannot be read as a JSON object."""


def _as_object(parse: Callable[[], Any]) -> dict[str, Any]:
    try:
        manifest = parse()
    except (OSError, ValueError) as exc:
        msg = f'{MANIFEST_FILENAME} in the export is unreadable: {exc}'
        raise ExportManifestUnreadableError(msg) from exc
    if not isinstance(manifest, dict):
        msg = f'{MANIFEST_FILENAME} in the export is not a JSON object'
        raise ExportManifestUnreadableError(msg)
    return manifest


def read_manifest_file(folder: Path) -> dict[str, Any] | None:
    """The manifest of the export in the local ``folder``; ``None`` when it holds none.

    Raises:
        ExportManifestUnreadableError: the file is there but is not a JSON object.
    """
    path = folder / MANIFEST_FILENAME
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
    try:
        with export_store().open_read(export_object_key(folder, MANIFEST_FILENAME)) as handle:
            return _as_object(lambda: json.load(handle))
    except FileNotFoundError:
        return None


def export_object_key(folder: Path, *parts: str) -> str:
    """The store key of the export ``folder`` (or of ``parts`` below it)."""
    return exports_key(*export_name_of(folder).split('/'), *parts)


def _read_text(folder: Path, filename: str) -> str | None:
    """A small text file of the export ``folder`` (a file, or on a bucket its object); ``None``
    when the export holds none."""
    if not store_is_bucket():
        path = folder / filename
        return path.read_text(encoding='utf-8') if path.is_file() else None
    try:
        with export_store().open_read(export_object_key(folder, filename)) as handle:
            return bytes(handle.read()).decode('utf-8')
    except FileNotFoundError:
        return None


def read_export_names(folder: Path) -> dict[int, str]:
    """``{dense id: class name}`` from the ``data.yaml`` of the export ``folder``; ``{}`` when the
    export holds none. The same parser reads a file and a bucket object."""
    text = _read_text(folder, DATA_YAML_FILENAME)
    return {} if text is None else class_map.parse_names(text)


def read_export_registry_ids(folder: Path) -> dict[int, int]:
    """``{registry class id: dense id}`` from the ``class_registry.json`` of the export ``folder``;
    ``{}`` when the export holds none."""
    text = _read_text(folder, CLASS_REGISTRY_FILENAME)
    return {} if text is None else class_map.parse_export_id_map(text)


def export_label_stems(folder: Path, split: str) -> set[str]:
    """The file stems of the label files of one split of the export ``folder``, from the folder or,
    on a bucket, from the object keys of its listing (nothing is downloaded)."""
    if not store_is_bucket():
        return {p.stem for p in (folder / 'labels' / split).rglob('*.txt')}
    keys = export_store().list_prefix(export_object_key(folder, 'labels', split))
    return {PurePosixPath(k).stem for k in keys if k.endswith('.txt')}
