"""The boxes an image view draws: one per item and one per region box, with the label and the
tone (how the box looks) decided here so the browser only paints what it is given."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from src.clients.occ_locks import is_locked_box, lock_includes
from src.config import get_region_fields
from src.domain.detector_ids import detector_id
from src.domain.region_boxes import read_boxes
from src.schemas.curation.images import BoxLabelKind, BoxTone, BoxView, DetectorView
from src.services.curation.geometry_wire import (
    geometry_lock_label,
    is_editor_locked,
    region_box_lock_label,
)
from src.services.curation.wire import (
    DISPLAY_NAME_FIELDS,
    item_display_name,
    parse_xyxy,
    region_box_name,
)
from src.services.curation.wire_record import _record_box, serialize_records


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from src.config import RegionFields
    from src.db.repos.item_records import ItemRecord
    from src.domain.region_boxes import RegionBox

UNLABELED_LABEL: Final = 'unlabeled'


def box_source_fields() -> list[str]:
    """The stored fields :func:`item_box_views` reads, for a query that draws the boxes of items
    without fetching whole documents (the gallery card). Each part is declared beside the code
    that reads it; ``tests/curation/test_image_box_names.py`` fails when the serializer reads a
    field that is not here."""
    return list(
        dict.fromkeys(
            [
                'crop_id',
                'bbox_norm',
                'class_id',
                'class_name',
                'class_validated',
                'class_excluded',
                'test_holdout',
                'geometry_revision',
                'box_detector',
                'box_detector_version',
                *lock_includes(),
                *DISPLAY_NAME_FIELDS,
            ]
        )
    )


def is_labeled(src: dict[str, Any]) -> bool:
    """An item with a class (the registry id is the mark; an unlabeled proposal has none)."""
    return src.get('class_id') is not None


def item_label(src: dict[str, Any]) -> tuple[str, BoxLabelKind]:
    """The item's served display name and its kind; ``unlabeled`` when nothing names it."""
    named = item_display_name(src)
    kind = named['display_name_kind']
    return named['display_name'] or UNLABELED_LABEL, cast('BoxLabelKind', kind)


def item_tone(src: dict[str, Any]) -> BoxTone:
    if src.get('class_excluded'):
        return 'rejected'
    if src.get('test_holdout'):
        return 'holdout'
    if src.get('class_validated'):
        return 'validated'
    return 'machine' if is_labeled(src) else 'unlabeled'


def item_box_views(
    src: dict[str, Any], crop_id: str, storage: RegionFields | None = None
) -> list[BoxView]:
    """The item's own box, then each region box it holds."""
    f = storage or get_region_fields()
    label, label_kind = item_label(src)
    class_name = str(src['class_name']) if is_labeled(src) and src.get('class_name') else None
    tone = item_tone(src)
    views: list[BoxView] = []
    if (item_box := parse_xyxy(src.get('bbox_norm'))) is not None:
        views.append(
            BoxView(
                crop_id=crop_id,
                kind='item',
                bbox_norm=item_box,
                label=label,
                label_kind=label_kind,
                class_name=class_name,
                tone=tone,
                locked=is_editor_locked(src),
                lock_label=geometry_lock_label(src),
                geometry_revision=int(src.get('geometry_revision') or 0),
                detector=_text(src.get('box_detector')),
                detector_version=_text(src.get('box_detector_version')),
            )
        )
    for ordinal, box in enumerate(read_boxes(src, f), start=1):
        if (region_box := parse_xyxy(list(box.bbox_norm))) is None:
            continue
        box_tone = _region_tone(tone, box, locked=is_locked_box(box))
        views.append(
            BoxView(
                crop_id=crop_id,
                box_id=box.box_id,
                kind='region',
                bbox_norm=region_box,
                label=region_box_name(box, ordinal),
                label_kind='region',
                class_name=class_name,
                tone=box_tone,
                state=box.state,
                locked=is_locked_box(box),
                lock_label=region_box_lock_label(box, locked=is_locked_box(box)),
            )
        )
    return views


def record_box_views(
    records: Sequence[ItemRecord], names: Mapping[int, tuple[str, str]]
) -> list[BoxView]:
    """The boxes of typed item records: each item's own box, then its region boxes.

    ``names`` maps ``analyser_id`` to ``(name, version)`` (:func:`~src.db.repos.photo_reads.analyser_names`):
    the served detector of an item's box is the analyser of ``detector_analyser_id`` (``None`` for
    a box a person moved or drew, where the pair is cleared), never the one that set the class."""
    views: list[BoxView] = []
    for record, wire in zip(records, serialize_records(records), strict=True):
        crop_id = str(wire['crop_id'])
        label = str(wire['display_name']) or UNLABELED_LABEL
        label_kind = cast('BoxLabelKind', wire['display_name_kind'])
        class_name = str(wire['class_name']) if is_labeled(wire) and wire['class_name'] else None
        tone = item_tone(wire)
        analyser = record.state.detector_analyser_id
        detector, version = (
            names.get(analyser, (None, None)) if analyser is not None else (None, None)
        )
        if (item_box := parse_xyxy(wire['bbox_norm'])) is not None:
            views.append(
                BoxView(
                    crop_id=crop_id,
                    kind='item',
                    bbox_norm=item_box,
                    label=label,
                    label_kind=label_kind,
                    class_name=class_name,
                    tone=tone,
                    locked=bool(wire['geometry_locked']),
                    lock_label=wire['lock_label'],
                    geometry_revision=int(wire['geometry_revision'] or 0),
                    detector=detector,
                    detector_version=version or None,
                )
            )
        for ordinal, stored in enumerate(record.boxes, start=1):
            box = _record_box(stored)
            if (region_box := parse_xyxy(list(box.bbox_norm))) is None:
                continue
            locked = is_locked_box(box)
            views.append(
                BoxView(
                    crop_id=crop_id,
                    box_id=box.box_id,
                    kind='region',
                    bbox_norm=region_box,
                    label=region_box_name(box, ordinal),
                    label_kind='region',
                    class_name=class_name,
                    tone=_region_tone(tone, box, locked=locked),
                    state=box.state,
                    locked=locked,
                    lock_label=region_box_lock_label(box, locked=locked),
                )
            )
    return views


def _region_tone(item_tone_: BoxTone, box: RegionBox, *, locked: bool) -> BoxTone:
    if box.state == 'rejected':
        return 'rejected'
    if item_tone_ in ('machine', 'unlabeled') and locked:
        return 'validated'
    return item_tone_


def _text(value: object) -> str | None:
    return str(value) if value else None


def boxes_of(docs: Iterable[tuple[str, dict[str, Any]]]) -> list[BoxView]:
    """Every box of ``(crop_id, stored item)`` pairs, in the order given."""
    return [view for crop_id, src in docs for view in item_box_views(src, crop_id)]


def detectors_of(boxes: Iterable[BoxView]) -> list[DetectorView]:
    """The detectors of a photo's boxes in order of first appearance, with their box counts.

    A detector is a name and a version; a box with no stored origin (a region box, a drawn or moved
    box) belongs to none. The label carries the version only when the photo holds more than one
    version of that name."""
    counts: dict[tuple[str, str | None], int] = {}
    for box in boxes:
        if box.detector is not None:
            key = (box.detector, box.detector_version)
            counts[key] = counts.get(key, 0) + 1
    versions_of: dict[str, int] = {}
    for name, _version in counts:
        versions_of[name] = versions_of.get(name, 0) + 1
    return [
        DetectorView(
            id=detector_id(name, version),
            name=name,
            version=version,
            label=f'{name} ({version})' if version and versions_of[name] > 1 else name,
            n_boxes=n,
        )
        for (name, version), n in counts.items()
    ]
