"""Object rows for the multi-class export: manifest rows to rows, dense class ids.

Turns the manifest of the validated-items cohort into :class:`_ExportRow` objects (skipping
rows that cannot be exported and counting why), and renumbers registry
class ids to the dense ids written into the label files.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.services.curation.export_images import normalized_box
from src.services.curation.export_readiness import NothingToExportError
from src.services.curation.export_support import (
    _build_export_id_map,
    _ExportRow,
    _remap_rows_to_export_ids,
)


if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.clients.curation_opensearch import ClassRegistryFile


def manifest_to_rows(
    manifest: Iterable[dict[str, Any]],
) -> tuple[list[_ExportRow], dict[str, int], dict[str, int]]:
    """Object rows for every manifest row with a usable box and a class.

    Returns ``(rows, skipped, photo_items)``; ``skipped`` counts the rows left out by reason (a
    manifest row always names its photo, so ``no_image_id`` stays 0 and keeps its place on the
    wire), ``photo_items`` is each image's count of items an export may not ignore. A skipped row
    that sits on an exported image is still counted there as an unlabeled object.
    """
    rows: list[_ExportRow] = []
    skipped = {'no_image_id': 0, 'no_usable_box_or_class': 0}
    photo_items: dict[str, int] = {}
    for row in manifest:
        photo_items[row['image_id']] = row['photo_items']
        box = normalized_box(row['bbox'])
        class_id = row['class_id']
        if box is None or class_id is None:
            skipped['no_usable_box_or_class'] += 1
            continue
        rows.append(
            _ExportRow(
                item_id=row['crop_id'],
                image_id=row['image_id'],
                image_path=row['storage_key'],
                bbox_norm=list(box),
                class_id=int(class_id),
                class_name=str(row['class_name'] or class_id),
                has_test_crop=bool(row['holdout']),
                dataset_split=row['dataset_split'] or None,
                import_source_stem=row['source_stem'] or None,
                photo_key=row['photo_key'],
            )
        )
    return rows, skipped, photo_items


def to_dense_ids(
    rows: list[_ExportRow], registry_file: ClassRegistryFile
) -> tuple[list[_ExportRow], dict[int, int], dict[str, int]]:
    """Renumber rows to dense export ids; refuses when no row has a registered class.

    Returns ``(rows, id_map, dropped_unregistered)`` where ``dropped_unregistered``
    counts the rows left out by registry class id.
    """
    id_map = _build_export_id_map(registry_file.classes)
    dropped_unregistered: dict[str, int] = {}
    for row in rows:
        if row.class_id not in id_map:
            key = str(row.class_id)
            dropped_unregistered[key] = dropped_unregistered.get(key, 0) + 1
    rows = _remap_rows_to_export_ids(rows, id_map)
    if not rows:
        raise NothingToExportError(
            'every validated item has a class id that is not in the class registry '
            f'(or is deprecated): {dict(sorted(dropped_unregistered.items()))}'
        )
    return rows, id_map, dropped_unregistered


def dense_class_names(registry_file: ClassRegistryFile, id_map: dict[int, int]) -> list[str]:
    name_by_registry_id = {c.class_id: c.class_name for c in registry_file.classes}
    names: list[str] = [''] * len(id_map)
    for registry_id, dense_id in id_map.items():
        names[dense_id] = name_by_registry_id.get(registry_id, str(registry_id))
    return names
