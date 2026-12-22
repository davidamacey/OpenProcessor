"""Dataset scanning: read a directory (YOLO, COCO, Pascal VOC or Open Images
format) into an ordered, format-neutral :class:`DatasetScan` — no writes,
no database, no frame engine. ``POST /datasets/preview`` and the import job
both call :func:`scan_dataset`; the job re-runs the same scan so preview
stays advisory and the job authoritative.

``scan_dataset`` is the one entry point: it applies the path policy to the
root, detects the format, and dispatches to the reader.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from src.services.curation.dataset_import.paths import (
    DatasetPathNotAllowedError,
    allow_under,
    source_root,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.services.curation.dataset_import.coco import CocoAnnotationFile
    from src.services.curation.dataset_import.issues import IssueCollector
    from src.services.curation.dataset_import.native_common import ImageSizes
    from src.services.curation.dataset_import.op_export import OpExportInfo
    from src.services.curation.dataset_import.options import DatasetSource
    from src.services.curation.dataset_import.paths import PathGuard


LabelState = Literal['labeled', 'negative', 'unlabeled']
DatasetFormat = Literal[
    'yolo',
    'coco',
    'voc',
    'openimages',
    'cvat',
    'labelstudio',
    'kitti',
    'createml',
    'labelme',
    'openprocessor_export',
    'project',
]


class FormatUndetectedError(Exception):
    pass


@dataclass(frozen=True)
class LabelBox:
    dataset_class: str
    bbox_norm: tuple[float, float, float, float]


@dataclass
class ScanEntry:
    """One dataset image, format-neutral. Consumed by
    ``dataset_import/job.py``'s per-image import flow and by
    P4's project-source reader."""

    rel_path: str
    source_stem: str
    abs_image_path: Path
    split: str | None
    label_state: LabelState
    boxes: list[LabelBox] = field(default_factory=list)
    stratum: str | None = None
    hard_negative: bool = False
    """An OpenProcessor-export ``neg:`` frame: a human marked a detector
    region false-positive there."""
    declared_size: tuple[int, int] | None = None
    """A COCO image's declared ``(width, height)``; the job compares it with
    the decoded size (``image_size_mismatch``)."""
    stem_kind: Literal['frame', 'item_crop'] | None = None
    """How an OpenProcessor-export stem resolves to existing docs: a
    whole frame (``image_id``) or an item crop (``crop_id``). ``None`` for
    every other source."""
    stored_key: str | None = None
    """The key of the stored original an OpenProcessor-export stem resolved to (``resolve_stems``):
    the entry is loaded by this key, never from ``abs_image_path``."""


@dataclass
class DatasetScan:
    format: DatasetFormat
    root: Path
    entries: list[ScanEntry]
    issues: IssueCollector
    class_ids: dict[str, int] = field(default_factory=dict)
    """dataset_class -> the dataset's own integer id for it (YOLO index, COCO
    category id, export dense id). Reported only: never compared with a
    registry id."""
    op_export: OpExportInfo | None = None
    class_box_counts: dict[str, int] = field(default_factory=dict)
    """dataset_class -> total box count across every entry (only classes
    with >=1 box need a mapping decision)."""


def _is_yaml_file(root: Path) -> bool:
    return root.is_file() and root.suffix in ('.yaml', '.yml')


def _has_data_yaml(root: Path) -> bool:
    return any((root / name).is_file() for name in ('data.yaml', 'data.yml', 'dataset.yaml'))


def _has_coco_json(root: Path) -> bool:
    annotations_dir = root / 'annotations'
    return annotations_dir.is_dir() and any(annotations_dir.glob('*.json'))


def _child_has_images(root: Path) -> bool:
    children = sorted(root.iterdir()) if root.is_dir() else ()
    return any(child.is_dir() and (child / 'images').is_dir() for child in children)


def detect_format(root: Path) -> DatasetFormat:
    """First match wins; the order is the documented precedence."""
    from src.services.curation.dataset_import.createml import is_createml
    from src.services.curation.dataset_import.cvat import is_cvat
    from src.services.curation.dataset_import.kitti import is_kitti
    from src.services.curation.dataset_import.labelme import is_labelme
    from src.services.curation.dataset_import.labelstudio import is_labelstudio
    from src.services.curation.dataset_import.op_export import is_op_export
    from src.services.curation.dataset_import.openimages import is_openimages
    from src.services.curation.dataset_import.voc import is_voc

    rules: tuple[tuple[DatasetFormat, Callable[[Path], bool]], ...] = (
        ('openprocessor_export', is_op_export),
        ('yolo', _is_yaml_file),
        ('yolo', _has_data_yaml),
        # `images/` + `annotations/*.json` is the usual COCO layout; a `labels/`
        # directory is what marks `images/` as YOLO's.
        ('coco', lambda r: _has_coco_json(r) and not (r / 'labels').is_dir()),
        ('voc', is_voc),
        ('openimages', is_openimages),
        ('cvat', is_cvat),
        ('labelstudio', is_labelstudio),
        ('createml', is_createml),
        ('labelme', is_labelme),
        ('kitti', is_kitti),
        ('yolo', lambda r: (r / 'images').is_dir()),
        ('yolo', _child_has_images),
        ('coco', _has_coco_json),
    )
    for fmt, matches in rules:
        if matches(root):
            return fmt
    raise FormatUndetectedError(str(root))


def source_sha(scan: DatasetScan) -> str:
    """sha256 over sorted (rel_path, size) per image, plus the ordered
    dataset class names with their box counts, plus the label content
    (encoded as the boxes themselves, since a full second read of every
    label file's raw bytes is the job's job, not the scan's).

    Simplification note: the intended design hashes label FILE
    BYTES directly (so an edit that doesn't change parsed boxes, e.g. a
    reordered row, still changes the hash) and separately hashes image
    (path, size). This implementation hashes over the parsed
    ``ScanEntry`` list instead — deterministic and idempotency-preserving
    for this pass's purposes (unchanged input -> unchanged key), but a
    label file edited in a way that reparsess to the same boxes would
    not change this hash where the spec's would. See the wave report.
    """
    hasher = hashlib.sha256()
    for entry in sorted(scan.entries, key=lambda e: e.rel_path):
        try:
            size = entry.abs_image_path.stat().st_size
        except OSError:
            size = -1
        hasher.update(f'{entry.rel_path}|{size}|{entry.split}|{entry.label_state}'.encode())
        for box in entry.boxes:
            hasher.update(
                f'|{box.dataset_class}|{box.bbox_norm[0]:.6f},{box.bbox_norm[1]:.6f},'
                f'{box.bbox_norm[2]:.6f},{box.bbox_norm[3]:.6f}'.encode()
            )
    for name in sorted(scan.class_box_counts):
        hasher.update(f'#{name}={scan.class_box_counts[name]}'.encode())
    return hasher.hexdigest()


def class_box_counts(entries: list[ScanEntry]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in entries:
        for box in entry.boxes:
            counts[box.dataset_class] = counts.get(box.dataset_class, 0) + 1
    return counts


def _coco_files(source: DatasetSource, root: Path) -> list[CocoAnnotationFile]:
    from src.services.curation.dataset_import.coco import CocoAnnotationFile
    from src.services.curation.dataset_import.paths import resolve_ref

    if source.coco_annotations:
        return [
            CocoAnnotationFile(Path(f.path), Path(f.images_dir), f.split)
            for f in source.coco_annotations
        ]
    images_dir = root / 'images' if (root / 'images').is_dir() else root
    return [
        CocoAnnotationFile(ann, images_dir)
        for ann in sorted((root / 'annotations').glob('*.json'))
        if resolve_ref(root, f'annotations/{ann.name}') is not None
    ]


def _scan_path_reader(
    fmt: DatasetFormat, root: Path, path_guard: PathGuard, sizes: ImageSizes
) -> DatasetScan | None:
    """The scan of a format whose reader takes only the root and the guard, or
    ``None`` for any other format."""
    from src.services.curation.dataset_import.createml import scan_createml
    from src.services.curation.dataset_import.cvat import scan_cvat
    from src.services.curation.dataset_import.kitti import scan_kitti
    from src.services.curation.dataset_import.labelme import scan_labelme
    from src.services.curation.dataset_import.labelstudio import scan_labelstudio
    from src.services.curation.dataset_import.openimages import scan_openimages
    from src.services.curation.dataset_import.voc import scan_voc

    if fmt == 'openimages':
        return scan_openimages(root, path_guard=path_guard)
    readers: dict[str, Callable[..., DatasetScan]] = {
        'voc': scan_voc,
        'cvat': scan_cvat,
        'labelstudio': scan_labelstudio,
        'kitti': scan_kitti,
        'createml': scan_createml,
        'labelme': scan_labelme,
    }
    reader = readers.get(fmt)
    return None if reader is None else reader(root, path_guard=path_guard, sizes=sizes)


def _scan_once(
    source: DatasetSource,
    path_guard: PathGuard,
    missing_label: str,
    sizes: ImageSizes,
    local: Path | None,
) -> DatasetScan:
    from src.services.curation.dataset_import.coco import scan_coco
    from src.services.curation.dataset_import.yolo import scan_yolo

    root = local or source_root(source)
    if not path_guard(root):
        raise DatasetPathNotAllowedError(str(root))
    fmt: DatasetFormat = source.format if source.format != 'auto' else _auto_format(source, root)
    if fmt == 'yolo':
        return scan_yolo(root, missing_label=missing_label, path_guard=path_guard)
    if fmt == 'coco':
        files = _coco_files(source, root)
        for f in files:
            if not path_guard(f.path):
                raise DatasetPathNotAllowedError(str(f.path))
        return scan_coco(files, path_guard=path_guard)
    scan = _scan_path_reader(fmt, root, path_guard, sizes)
    if scan is not None:
        return scan
    from src.services.curation.dataset_import.op_export import read_op_export

    return read_op_export(root, path_guard=path_guard)


def front_keys(images: list[Path]) -> list[tuple[Path, str]]:
    """``(image, file key)`` of each image the front can name; an image under no mounted root
    (for example one only readable under the export root) has no key and stays unsized."""
    from src.clients import photo_path_keys
    from src.clients.storage.roots import RootNotConfiguredError

    keyed: list[tuple[Path, str]] = []
    for image in images:
        try:
            keyed.append((image, photo_path_keys.file_key(str(image))))
        except (photo_path_keys.UnservablePathError, RootNotConfiguredError):
            continue
    return keyed


async def _fill_sizes(sizes: ImageSizes) -> None:
    """One ``fingerprint`` call for every image a reader asked the size of; an image the front
    cannot read stays unknown, and the reader reports it as ``image_unreadable``."""
    from src.clients import photo_path, photo_path_answers

    keyed = await asyncio.to_thread(front_keys, list(sizes.wanted))
    if not keyed:
        return
    answers = await photo_path.get_photo_path_client().fingerprint(
        [key for _, key in keyed], dimensions=True
    )
    for (image, _key), answer in zip(keyed, answers, strict=True):
        if isinstance(answer, photo_path_answers.Fingerprint):
            sizes.known[image] = (answer.width, answer.height)


async def scan_dataset(
    source: DatasetSource,
    *,
    path_guard: PathGuard,
    missing_label: str = 'unlabeled',
    local: Path | None = None,
) -> DatasetScan:
    """Scan ``source`` (YOLO, COCO, Pascal VOC, Open Images, CVAT, Label Studio,
    KITTI, CreateML, LabelMe or an OpenProcessor export) into a :class:`DatasetScan`.

    ``local`` is the folder an export of a bucket was downloaded into
    (:func:`~src.services.curation.dataset_import.paths.local_source`); it is read instead of
    the folder ``source`` names, and ``path_guard`` accepts what lies under it.

    Raises :class:`DatasetPathNotAllowedError` when the root (or an explicit
    COCO annotation/images path) fails ``path_guard``, and
    :class:`FormatUndetectedError` when no format rule matches. Nothing is
    written and no image is opened. A format that does not declare an image's size
    (KITTI, CreateML, a VOC or LabelMe file without one) has the Rust front read it: the
    first pass notes the images it needs, one batched ``fingerprint`` call answers them and
    the second pass uses the answers. A dataset that declares every size is read once.
    """
    from src.services.curation.dataset_import.native_common import ImageSizes

    sizes = ImageSizes()
    if local is not None:
        path_guard = allow_under(path_guard, local)
    scan = await asyncio.to_thread(_scan_once, source, path_guard, missing_label, sizes, local)
    if not sizes.wanted:
        return scan
    await _fill_sizes(sizes)
    return await asyncio.to_thread(_scan_once, source, path_guard, missing_label, sizes, local)


def _auto_format(source: DatasetSource, root: Path) -> DatasetFormat:
    if source.coco_annotations:
        return 'coco'
    return detect_format(root)


__all__ = [
    'DatasetFormat',
    'DatasetScan',
    'FormatUndetectedError',
    'LabelBox',
    'LabelState',
    'ScanEntry',
    'class_box_counts',
    'detect_format',
    'scan_dataset',
    'source_sha',
]
