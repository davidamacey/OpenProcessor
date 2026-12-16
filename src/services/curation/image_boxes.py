"""The boxes an image view draws: one per item and one per region box, with the label and the
tone (how the box looks) decided here so the browser only paints what it is given."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Final, cast

from src.domain.detector_ids import detector_id
from src.domain.region_boxes import is_locked_box
from src.schemas.curation.images import BoxLabelKind, BoxTone, BoxView, DetectorView
from src.schemas.curation.project_features import DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE
from src.services.curation.geometry_wire import region_box_lock_label
from src.services.curation.wire import parse_xyxy, region_box_name
from src.services.curation.wire_record import record_box, serialize_records, text_shown


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from src.db.repos.item_records import ItemRecord
    from src.domain.region_boxes import RegionBox

UNLABELED_LABEL: Final = 'unlabeled'


def is_labeled(src: dict[str, Any]) -> bool:
    """An item with a class (the registry id is the mark; an unlabeled proposal has none)."""
    return src.get('class_id') is not None


def item_tone(src: dict[str, Any]) -> BoxTone:
    if src.get('class_excluded'):
        return 'rejected'
    if src.get('test_holdout'):
        return 'holdout'
    if src.get('class_validated'):
        return 'validated'
    return 'machine' if is_labeled(src) else 'unlabeled'


def record_box_views(
    records: Sequence[ItemRecord], names: Mapping[int, tuple[str, str]]
) -> list[BoxView]:
    """The boxes of typed item records: each item's own box, then its region boxes.

    ``names`` maps ``analyser_id`` to ``(name, version)`` (:func:`~src.db.repos.photo_reads.analyser_names`):
    the served detector of an item's box is the analyser of ``detector_analyser_id`` (``None`` for
    a box a person moved or drew, where the pair is cleared), never the one that set the class."""
    views: list[BoxView] = []
    # A box view carries no probe field, so the floor that decides ``probe_actionable`` is not read.
    wires = serialize_records(records, probe_floor=DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE)
    for record, wire in zip(records, wires, strict=True):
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
                    row_name=label,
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
        shown = text_shown(record)
        for ordinal, stored in enumerate(record.boxes, start=1):
            box = record_box(stored, text_shown=shown)
            if (region_box := parse_xyxy(list(box.bbox_norm))) is None:
                continue
            locked = is_locked_box(box)
            name = region_box_name(box, ordinal)
            views.append(
                BoxView(
                    crop_id=crop_id,
                    box_id=box.box_id,
                    kind='region',
                    bbox_norm=region_box,
                    label=name,
                    row_name=name,
                    label_kind='region',
                    class_name=class_name,
                    tone=_region_tone(tone, box, locked=locked),
                    state=box.state,
                    locked=locked,
                    lock_label=region_box_lock_label(box, locked=locked),
                )
            )
    return _numbered(views)


def _numbered(views: list[BoxView]) -> list[BoxView]:
    """Give the item boxes that share a label a number, in the order served, so a list of
    objects reads "person 1", "person 2"; a label held by one object is left as it is."""
    held = Counter(v.label for v in views if v.kind == 'item')
    seen: Counter[str] = Counter()
    numbered: list[BoxView] = []
    for view in views:
        if view.kind == 'item' and held[view.label] > 1:
            seen[view.label] += 1
            numbered.append(
                view.model_copy(update={'row_name': f'{view.label} {seen[view.label]}'})
            )
        else:
            numbered.append(view)
    return numbered


def _region_tone(item_tone_: BoxTone, box: RegionBox, *, locked: bool) -> BoxTone:
    if box.state == 'rejected':
        return 'rejected'
    if item_tone_ in ('machine', 'unlabeled') and locked:
        return 'validated'
    return item_tone_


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
