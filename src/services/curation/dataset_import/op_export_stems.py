"""Resolve OpenProcessor-export stems to docs the project already holds
, so a re-import into the project that exported the dataset
attaches labels to the original image/item instead of ingesting the
exporter's resized copy.

* ``frame`` stems (multi-class and whole-frame single-class exports) are
  ``image_id`` values: the images doc with that id.
* ``item_crop`` stems are ``crop_id`` values: the items doc with that id; its
  boxes are in the crop's frame and are projected into the source frame with
  :func:`~src.services.detection.cascade_detect.crop_norm_to_source_norm`.

A stem is only ever used as a document id here, never as a path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.clients import photo_path_keys
from src.clients.storage.roots import RootNotConfiguredError
from src.db.repos.photo_reads import crops_of_photos, photo_storage_keys
from src.db.session import async_session_factory, project_tx
from src.domain.wire_ids import to_uuid
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.dataset_import.scan import LabelBox
from src.services.detection.cascade_detect.sanity import crop_norm_to_source_norm


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.repos.photo_reads import CropOfPhoto
    from src.services.curation.dataset_import.issues import IssueCollector
    from src.services.curation.dataset_import.scan import ScanEntry


@dataclass(frozen=True)
class StemResolution:
    kind: Literal['frame', 'item_crop']
    image_id: str
    storage_key: str
    """The stored original's key: the import reads the photo by it (a photo kept in a bucket store
    has no local path)."""
    crop_id: str | None = None
    crop_bbox_norm: tuple[float, float, float, float] | None = None
    """``item_crop``: the item's own box in the source frame (the parent the
    crop was cut from)."""


def _wire_stems(stems: Sequence[str]) -> list[str]:
    """The stems that are well-formed wire ids; any other can name no photo or item."""
    out: list[str] = []
    for stem in stems:
        try:
            to_uuid(stem)
        except ValueError:
            continue
        out.append(stem)
    return out


async def read_stems(
    frame_stems: Sequence[str], crop_stems: Sequence[str]
) -> tuple[dict[str, str], dict[str, CropOfPhoto]]:
    """The photos (storage keys) and items the stems name in the bound project: two set reads."""
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        photos = await photo_storage_keys(session, project, _wire_stems(frame_stems))
        crops = await crops_of_photos(session, project, _wire_stems(crop_stems))
    return photos, crops


def _held(storage_key: str) -> bool:
    """Whether a configured root or the store holds ``storage_key`` (``kept_location`` names it)."""
    try:
        photo_path_keys.kept_location(storage_key)
    except (photo_path_keys.UnservablePathError, RootNotConfiguredError):
        return False
    return True


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    try:
        x1, y1, x2, y2 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


async def resolve_stems(
    entries: Sequence[ScanEntry], *, issues: IssueCollector | None = None
) -> dict[str, StemResolution]:
    """``{source_stem: StemResolution}`` for every entry whose stem names a
    doc this project already holds. Unresolved stems are simply absent (the
    caller ingests that file as a new image). With ``issues``, records
    ``images_reused_by_stem`` (info) and ``item_crop_export_imported_as_frames``
    (warning, an unresolved ``item_crop`` stem)."""
    frame_stems = sorted({e.source_stem for e in entries if e.stem_kind == 'frame'})
    crop_stems = sorted({e.source_stem for e in entries if e.stem_kind == 'item_crop'})
    resolved: dict[str, StemResolution] = {}
    photos, crops = await read_stems(frame_stems, crop_stems)
    for stem, key in photos.items():
        if _held(key):
            resolved[stem] = StemResolution('frame', stem, key)
    for stem, crop in crops.items():
        bbox = _bbox(crop.bbox)
        if _held(crop.storage_key) and bbox:
            resolved[stem] = StemResolution(
                'item_crop', crop.image_id, crop.storage_key, stem, bbox
            )

    if issues is not None:
        for entry in entries:
            if entry.source_stem in resolved:
                issues.add('images_reused_by_stem', file=entry.rel_path)
            elif entry.stem_kind == 'item_crop':
                issues.add('item_crop_export_imported_as_frames', file=entry.rel_path)
    return resolved


def project_item_crop_boxes(
    boxes: Sequence[LabelBox], resolution: StemResolution
) -> list[LabelBox]:
    """Project an ``item_crop`` entry's crop-frame boxes into the source
    frame of the item the crop was cut from. Boxes of any other resolution
    kind are returned unchanged."""
    if resolution.kind != 'item_crop' or resolution.crop_bbox_norm is None:
        return list(boxes)
    parent = resolution.crop_bbox_norm
    return [LabelBox(b.dataset_class, crop_norm_to_source_norm(b.bbox_norm, parent)) for b in boxes]


__all__ = ['StemResolution', 'project_item_crop_boxes', 'resolve_stems']
