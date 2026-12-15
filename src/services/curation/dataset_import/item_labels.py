"""Item-class labels of one image: match the dataset's boxes to the image's existing items, decide
per box what the import does, and build the claim (or opinion) each item is given.

Planning (:func:`plan_item_labels`) is pure and reads a snapshot of the image's items (the record's
fold, see :func:`~src.services.curation.dataset_import.record_write.read_photo_items`). Writing
(:func:`label_act`) runs inside the chunk's transaction on the item as the fold shows it under the
item lock: a validated label is a ``class_set`` claim of the import actor, which the fold ranks
below every live claim of a person, so an import never overrides a person; where a person decided,
the fold reports the conflict and the writer counts it (``ApplyOutcome.conflicts``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.db.repos.results import ResultWrite
from src.domain import claim_builders_import
from src.domain.box_overlap import iou
from src.domain.fold_locks import is_human_marker
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.services.detection.geometry import crop_id as make_crop_id
from src.services.record.human import Act


if TYPE_CHECKING:
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.dataset_import.mapping import MapTarget
    from src.services.curation.dataset_import.scan import LabelBox
    from src.services.record.human import Seen

LABEL_IOU_MATCH = 0.5

Action = Literal['created', 'updated', 'noop', 'locked_conflict']
"""``locked_conflict`` here is the frozen holdout (never written); a person's class is found by
the fold when the claim is written."""


def human_owned(src: dict[str, Any]) -> bool:
    """A person wrote this item's class: an import never overwrites it."""
    return is_human_marker(src.get('class_source')) or is_human_marker(src.get('label_source'))


@dataclass
class ItemPlan:
    box: LabelBox
    target: MapTarget
    crop_id: str
    action: Action
    existing: dict[str, Any] | None = None


def match_existing(
    existing: list[dict[str, Any]], boxes: list[LabelBox], *, image_id: str
) -> list[dict[str, Any] | None]:
    """For each box, the existing item it matches (or ``None``).

    A box matches the existing item with the same ``crop_id``, else the
    unclaimed one with the highest IoU >= :data:`LABEL_IOU_MATCH` (ties:
    lowest ``crop_id``); each item is claimed at most once.
    """
    by_id = {str(d['crop_id']): d for d in existing if d.get('crop_id')}
    claimed: set[str] = set()
    matches: list[dict[str, Any] | None] = []
    for box in boxes:
        cid = make_crop_id(image_id, list(box.bbox_norm))
        match: dict[str, Any] | None = None
        if cid in by_id and cid not in claimed:
            match = by_id[cid]
        else:
            best = 0.0
            for other_id in sorted(by_id):
                if other_id in claimed:
                    continue
                other_box = by_id[other_id].get('bbox_norm') or (0.0, 0.0, 0.0, 0.0)
                score = iou(tuple(other_box), box.bbox_norm)
                if score >= LABEL_IOU_MATCH and score > best:
                    best, match = score, by_id[other_id]
        if match is not None:
            claimed.add(str(match['crop_id']))
        matches.append(match)
    return matches


def plan_item_labels(
    existing: list[dict[str, Any]],
    boxes: list[tuple[LabelBox, MapTarget]],
    *,
    image_id: str,
) -> list[ItemPlan]:
    """One :class:`ItemPlan` per labeled box, in box order."""
    matches = match_existing(existing, [box for box, _ in boxes], image_id=image_id)
    plans: list[ItemPlan] = []
    for (box, target), match in zip(boxes, matches, strict=True):
        if match is None:
            cid = make_crop_id(image_id, list(box.bbox_norm))
            plans.append(ItemPlan(box, target, cid, 'created'))
        else:
            plans.append(_plan_existing(box, target, match))
    return plans


def _plan_existing(box: LabelBox, target: MapTarget, src: dict[str, Any]) -> ItemPlan:
    cid = str(src['crop_id'])
    if src.get('test_holdout'):
        return ItemPlan(box, target, cid, 'locked_conflict', src)  # a frozen item is never written
    same_class = src.get('class_name') == target.class_name
    owned = human_owned(src) or src.get('class_source') == LABEL_IMPORT_CLASS_SOURCE
    if same_class and owned:
        return ItemPlan(box, target, cid, 'noop', src)
    return ItemPlan(box, target, cid, 'updated', src)


def label_act(
    ctx: ImportContext, seen: Seen, target: MapTarget, *, op_id: str, analyser_id: int
) -> Act:
    """What the item is given for its class label; nothing when it is a frozen holdout item.

    ``validated`` trust: the import's ``class_set`` claim. ``suggestion`` trust: a machine opinion
    of source ``import_suggestion``, never written over a class a person or an import validated.
    """
    state = seen.state
    if state.holdout:
        return Act()
    class_name = str(target.class_name)
    classified = {
        'class_id': target.class_id,
        'class_name': class_name,
        'class_source': LABEL_IMPORT_CLASS_SOURCE,
    }
    if ctx.options.label_trust == 'validated':
        claims = claim_builders_import.import_label(
            seen.view,
            import_id=ctx.import_id,
            class_name=class_name,
            class_id_hint=target.class_id,
            op_id=op_id,
        )
        return Act(claims=claims, classified=classified)
    if state.class_validated or is_human_marker(state.class_source):
        return Act()
    row = {
        'item_key': seen.key,
        'source': 'import_suggestion',
        'analyser_id': analyser_id,
        'class_name': class_name,
        'class_id_hint': target.class_id,
        'outcome': 'matched',
        'confidence': 1.0,
        'import_id': uuid.UUID(ctx.import_id),
    }
    return Act(results=[ResultWrite('class_opinions', [row])], classified=classified)


__all__ = [
    'LABEL_IOU_MATCH',
    'ItemPlan',
    'human_owned',
    'label_act',
    'match_existing',
    'plan_item_labels',
]
