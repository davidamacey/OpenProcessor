"""COCO-format dataset reading.

The annotation JSON is untrusted input: its structure is validated before
use, ``file_name`` values resolve through
:func:`~src.services.curation.dataset_import.paths.resolve_ref` (no ``..``,
no absolute path, no symlink out), and a file over the size cap is refused
unread.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.services.curation.dataset_import.box_norm import CLAMP_TOLERANCE_NORM, normalize_box
from src.services.curation.dataset_import.issues import IssueCollector
from src.services.curation.dataset_import.limits import MAX_COCO_JSON_BYTES, preview_max_files
from src.services.curation.dataset_import.native_common import find_image
from src.services.curation.dataset_import.paths import (
    DatasetPathNotAllowedError,
    PathGuard,
    resolve_ref,
)
from src.services.curation.dataset_import.safe_json import loads_json
from src.services.curation.dataset_import.scan import (
    DatasetScan,
    LabelBox,
    LabelState,
    ScanEntry,
    class_box_counts,
)


@dataclass(frozen=True)
class CocoAnnotationFile:
    path: Path
    images_dir: Path
    split: str | None = None


def _infer_split(path: Path) -> str | None:
    name = path.stem.lower()
    if 'train' in name:
        return 'train'
    if 'val' in name:
        return 'val'
    if 'test' in name:
        return 'test'
    return None


def _load_json(f: CocoAnnotationFile, issues: IssueCollector) -> dict[str, Any] | None:
    name = f.path.name
    try:
        size = f.path.stat().st_size
        if size > MAX_COCO_JSON_BYTES:
            issues.add('dataset_file_too_large', file=name)
            return None
        data = loads_json(f.path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        issues.add('coco_json_invalid', file=name, detail={'error': str(exc)[:200]})
        return None
    if not isinstance(data, dict) or not all(
        isinstance(data.get(k), list) for k in ('images', 'annotations', 'categories')
    ):
        issues.add('coco_json_invalid', file=name)
        return None
    return data


def _categories(data: dict[str, Any], issues: IssueCollector, file_name: str) -> dict[Any, str]:
    categories: dict[Any, str] = {}
    name_counts: dict[str, int] = {}
    for c in data['categories']:
        if not isinstance(c, dict) or 'id' not in c or not isinstance(c.get('name'), str):
            issues.add('coco_json_invalid', file=file_name, detail={'reason': 'bad category'})
            continue
        categories[c['id']] = c['name']
        name_counts[c['name']] = name_counts.get(c['name'], 0) + 1
    for name, count in name_counts.items():
        if count > 1:
            issues.add('coco_category_duplicate_name', file=file_name, detail={'name': name})
    return categories


def _polygon_bbox(segmentation: Any) -> tuple[float, float, float, float]:
    """``(x, y, w, h)`` of the tight box around a COCO polygon segmentation (a list of flat
    ``[x1, y1, x2, y2, ...]`` rings), the box pycocotools derives from its mask
    (https://cocodataset.org/#format-data). Raises ``ValueError`` for anything else (run-length
    masks included) or a ring with no point."""
    if not isinstance(segmentation, list):
        raise ValueError('segmentation is not a polygon list')
    xs: list[float] = []
    ys: list[float] = []
    for ring in segmentation:
        if not isinstance(ring, list) or len(ring) % 2:
            raise ValueError('polygon ring is not an x, y list')
        xs.extend(float(v) for v in ring[0::2])
        ys.extend(float(v) for v in ring[1::2])
    if not xs:
        raise ValueError('polygon has no point')
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _annotation_box(
    ann: dict[str, Any], categories: dict[Any, str], width: Any, height: Any
) -> LabelBox | None:
    """The normalized box for one annotation (its ``bbox``, else the box of its polygon
    ``segmentation``), or ``None`` when its category, size or coordinates are unusable."""
    try:
        bx, by, bw, bh = (
            (float(v) for v in ann['bbox']) if 'bbox' in ann else _polygon_bbox(ann['segmentation'])
        )
        cat_name = categories.get(ann['category_id'])
        w, h = float(width), float(height)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (bx, by, bw, bh, w, h)):
        return None
    if cat_name is None or w <= 0 or h <= 0:
        return None
    norm = normalize_box(
        bx / w, by / h, (bx + bw) / w, (by + bh) / h, tolerance=CLAMP_TOLERANCE_NORM
    )
    if norm.box is None:
        return None
    return LabelBox(dataset_class=cat_name, bbox_norm=norm.box)


def _annotations_by_image(data: dict[str, Any]) -> dict[Any, list[dict[str, Any]]]:
    anns_by_image: dict[Any, list[dict[str, Any]]] = {}
    for ann in data['annotations']:
        if isinstance(ann, dict) and 'image_id' in ann:
            anns_by_image.setdefault(ann['image_id'], []).append(ann)
    return anns_by_image


def _image_boxes(
    anns: list[dict[str, Any]],
    categories: dict[Any, str],
    width: Any,
    height: Any,
    file_name: str,
    issues: IssueCollector,
) -> tuple[list[LabelBox], LabelState]:
    """One image's usable boxes and the label state they imply."""
    boxes: list[LabelBox] = []
    has_objects = False
    for ann in anns:
        has_objects = True
        if ann.get('iscrowd'):
            issues.add('coco_crowd_skipped', file=file_name)
            continue
        box = _annotation_box(ann, categories, width, height)
        if box is None:
            issues.add('coco_bbox_out_of_image', file=file_name)
            continue
        boxes.append(box)

    label_state: LabelState
    if not has_objects:
        label_state = 'negative'
    elif boxes:
        label_state = 'labeled'
    else:
        label_state = 'unlabeled'
    return boxes, label_state


def read_coco(
    files: list[CocoAnnotationFile],
    *,
    issues: IssueCollector,
    path_guard: PathGuard | None = None,
    class_ids: dict[str, int] | None = None,
) -> list[ScanEntry]:
    """Read one or more COCO annotation files into ``ScanEntry`` rows.

    Each file's ``categories[].name`` are the dataset classes;
    ``category_id`` is never compared with a registry id ("never
    by index"). A declared ``width``/``height`` is carried on the entry; the import job
    compares it with the size the front reads (``image_size_mismatch``).
    """
    entries: list[ScanEntry] = []
    for f in files:
        if path_guard is not None and not path_guard(f.images_dir):
            raise DatasetPathNotAllowedError(str(f.images_dir))
        data = _load_json(f, issues)
        if data is None:
            continue
        categories = _categories(data, issues, f.path.name)
        if class_ids is not None:
            for cat_id, cat_name in categories.items():
                if isinstance(cat_id, int):
                    class_ids[cat_name] = cat_id

        anns_by_image = _annotations_by_image(data)

        split = f.split or _infer_split(f.path)
        # The official download: ``annotations/instances_train2017.json`` beside ``train2017/``.
        folder = f.path.stem.removeprefix('instances_')

        for img in data['images']:
            if not isinstance(img, dict) or not isinstance(img.get('file_name'), str):
                issues.add('coco_json_invalid', file=f.path.name, detail={'reason': 'bad image'})
                continue
            file_name = img['file_name']
            direct = resolve_ref(f.images_dir, file_name)
            if direct is None:
                issues.add('image_path_not_servable', file=file_name)
                continue
            abs_path = find_image(
                [f.images_dir],
                [file_name, f'{folder}/{file_name}'],
                rel_file=file_name,
                issues=issues,
                path_guard=path_guard,
            )
            if abs_path is None:
                continue
            width, height = img.get('width'), img.get('height')
            declared = _declared_size(width, height)
            boxes, label_state = _image_boxes(
                anns_by_image.get(img.get('id'), []), categories, width, height, file_name, issues
            )

            entries.append(
                ScanEntry(
                    # Two splits may hold one file name in two folders; the import's rows are keyed by this path.
                    rel_path=file_name if abs_path == direct else f'{folder}/{file_name}',
                    source_stem=Path(file_name).stem,
                    abs_image_path=abs_path,
                    split=split,
                    label_state=label_state,
                    boxes=boxes,
                    declared_size=declared,
                )
            )
            if len(entries) > preview_max_files():
                issues.add('dataset_too_large', file=f.path.name)
                return entries
    return entries


def _declared_size(width: Any, height: Any) -> tuple[int, int] | None:
    try:
        w, h = int(width), int(height)
    except (TypeError, ValueError):
        return None
    return (w, h) if w > 0 and h > 0 else None


def scan_coco(
    files: list[CocoAnnotationFile], *, path_guard: PathGuard | None = None
) -> DatasetScan:
    issues = IssueCollector()
    class_ids: dict[str, int] = {}
    entries = read_coco(files, issues=issues, path_guard=path_guard, class_ids=class_ids)
    root = files[0].images_dir if files else Path()
    return DatasetScan(
        format='coco',
        root=root,
        entries=entries,
        issues=issues,
        class_ids=class_ids,
        class_box_counts=class_box_counts(entries),
    )


__all__ = ['CocoAnnotationFile', 'read_coco', 'scan_coco']
