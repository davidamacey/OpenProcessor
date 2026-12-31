"""The materialized export datasets of the bound project: the one scan the export list, the
last-export status and the dashboard's export step all read.

The scan lists the exports folder through the store (``list_folders``) and reads one manifest per
export (:func:`~src.services.curation.export_manifest.read_export_manifest_of`), so it answers the
same from a folder store and from a bucket and downloads nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.core.logging import get_logger
from src.services.curation.export import resolve_current_export_dir
from src.services.curation.export_manifest import (
    ExportManifestUnreadableError,
    read_export_manifest_of,
)
from src.services.curation.export_support import export_path, export_store, exports_key


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

logger = get_logger(__name__)

# Dataset kinds on the wire — the same ids the /methods `export` axis
# advertises for POST /export/{kind}.
MULTI_CLASS_DATASET_KIND = 'yolo'
SINGLE_CLASS_DATASET_KIND = 'single_class'


def read_manifest(d: Path) -> dict[str, Any] | None:
    """The manifest of the export ``d``; ``None`` when it has none or it is unreadable (a listing
    skips such an export, a status shows it as ``unknown``)."""
    try:
        return read_export_manifest_of(d)
    except ExportManifestUnreadableError as exc:
        logger.warning('export_manifest_skip', dir=str(d), error=str(exc))
        return None


def dataset_row(
    name: str, meta: dict[str, Any], *, kind: str, profile_name: str | None, is_current: bool
) -> dict[str, Any]:
    return {
        'kind': kind,
        'profile_name': profile_name,
        'export_name': name,
        'version_tag': meta.get('version_tag') or '',
        'image_count': meta.get('image_count'),
        'object_count': meta.get('object_count'),
        'split_counts': meta.get('split_counts'),
        'dataset_sha': meta.get('dataset_sha'),
        'exported_at': meta.get('exported_at') or meta.get('started_at'),
        # class_count is the registry size written into data.yaml
        # (nc); classes_with_objects is how many of those actually have a
        # labeled object in this export -- older manifests written before
        # this field existed serve null, never a fabricated 0.
        'class_count': meta.get('class_count'),
        'classes_with_objects': meta.get('classes_with_objects'),
        'images_not_copied': meta.get('images_not_copied'),
        'is_current': is_current,
    }


@dataclass(frozen=True)
class ExportVersion:
    """One export of the bound project with its manifest."""

    kind: str
    profile_name: str | None
    name: str
    meta: dict[str, Any]
    is_current: bool


def current_export_name(profile_name: str | None) -> str | None:
    """The name of the export the ``current`` pointer of the multi-class exports (``None``) or of
    one single-class profile names; ``None`` when no export was made yet."""
    from src.services.curation.export_models import SingleClassExportProfile
    from src.services.curation.export_single_class import resolve_current_single_class_dir

    try:
        if profile_name is None:
            return resolve_current_export_dir().name
        return resolve_current_single_class_dir(SingleClassExportProfile(name=profile_name)).name
    except FileNotFoundError:
        return None


def iter_export_versions() -> Iterator[ExportVersion]:
    """Every materialized export version of the bound project, with its manifest.

    Multi-class versions live directly under the exports folder
    (``<exports>/<version>/manifest.json``). Single-class exports live one
    level down under their profile's own folder
    (``<exports>/<profile_name>/<version>/manifest.json``), each with its own
    ``current`` link, so a child without a manifest is scanned as a profile folder.
    """
    from src.services.curation.export_models import SingleClassExportProfile

    store = export_store()
    current = current_export_name(None)
    for name in store.list_folders(exports_key()):
        if name == 'current':
            continue
        meta = read_manifest(export_path(exports_key(name)))
        if meta is not None:
            yield ExportVersion(MULTI_CLASS_DATASET_KIND, None, name, meta, name == current)
            continue
        profile = SingleClassExportProfile(name=name)
        profile_current = current_export_name(name)
        for version in store.list_folders(exports_key(name)):
            if version == profile.current_link_name:
                continue
            vmeta = read_manifest(export_path(exports_key(name, version)))
            if vmeta is not None:
                yield ExportVersion(
                    SINGLE_CLASS_DATASET_KIND, name, version, vmeta, version == profile_current
                )


def scan_export_datasets() -> list[dict[str, Any]]:
    """Every materialized dataset version of the bound project, as list rows."""
    return [
        dataset_row(
            v.name, v.meta, kind=v.kind, profile_name=v.profile_name, is_current=v.is_current
        )
        for v in iter_export_versions()
    ]
