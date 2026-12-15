"""Region-class labels: a dataset's region boxes on their parent items, the items made for boxes
with no parent, and the reviewed-negative "no region here" verdict.

A validated box is a ``box_created`` claim of the import actor and a reviewed negative a
``region_status_set`` claim; an unvalidated box (``label_trust: suggestion``) is a ``proposed``
row of ``region_boxes`` that carries the import's id (plan 15a section 2.3). An imported proposed
box is not the region worker's input: its poll reads boxes with ``import_id IS NULL`` and the
item's own ``item_region_results`` row is left as it was, so the worker never re-verifies a box the
dataset brought. A parent a person already owns (class, a box, a verdict) or a frozen holdout item
is never written: the conflict is reported instead.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING, Any

from src.config.region_source import CANDIDATE_IMPORT
from src.db.repos.results import ResultWrite
from src.domain import claim_builders_import
from src.domain.fold_locks import is_human_marker
from src.domain.region_boxes import box4, next_box_id
from src.services.curation.ingest_index import IMPORT_ANALYSER_NAME
from src.services.curation.item_doc import DetectedItem
from src.services.curation.region_box_edits import same_box
from src.services.record.human import Act


if TYPE_CHECKING:
    from src.domain.fold_state import BoxState
    from src.services.curation.dataset_import.context import ImportContext
    from src.services.curation.dataset_import.scan import LabelBox
    from src.services.record.human import Seen

STANDALONE_BOX_ID = 'b1'


@dataclasses.dataclass
class RegionWrite:
    act: Act = dataclasses.field(default_factory=Act)
    boxes: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    """The boxes the import adds to the item: ``box_id``, ``bbox_norm``, ``state``."""
    locked: bool = False
    """The item is a person's (or a frozen holdout's): nothing is written, the conflict is counted."""


def import_detected_item(
    ctx: ImportContext, bbox: tuple[float, float, float, float], width: int, height: int
) -> DetectedItem:
    """An object the import brings: its box, no class (the class is a claim or an opinion), and
    the import as its box origin."""
    return DetectedItem(
        bbox_pixel=(bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height),
        score=1.0,
        box_detector=IMPORT_ANALYSER_NAME,
        box_detector_version=ctx.import_id,
    )


def standalone_item(ctx: ImportContext, box: LabelBox, *, width: int, height: int) -> DetectedItem:
    """An item for a region box with no parent: its own bbox, no class, one region box equal to
    itself (written with the other regions once the item exists)."""
    return import_detected_item(ctx, box.bbox_norm, width, height)


def person_owns(seen: Seen) -> bool:
    """A person's class, holdout freeze, region verdict or region box is on the item."""
    state = seen.state
    return (
        state.holdout
        or is_human_marker(state.class_source)
        or is_human_marker(state.label_source)
        or (state.region_validated and state.region_verifier == 'human')
        or any(b.source == 'human' for b in seen.fold.boxes)
    )


def region_write(
    ctx: ImportContext,
    seen: Seen,
    label_boxes: list[LabelBox],
    *,
    op_id: str,
    analyser_id: int,
    negative: bool,
    standalone: bool = False,
) -> RegionWrite:
    """The region boxes of the dataset on one parent (possibly none: a reviewed negative).

    A box the item already holds (same place within the tolerance) is not written again, so a
    replayed chunk and a second import of the same boxes add nothing."""
    if person_owns(seen):
        return RegionWrite(locked=True)
    view = seen.view
    held: list[BoxState | _Held] = list(seen.fold.boxes)
    wanted = (
        [(STANDALONE_BOX_ID, view.bbox)]
        if standalone
        else [(None, lb.bbox_norm) for lb in label_boxes]
    )
    validated = ctx.options.label_trust == 'validated'
    seq = seen.state.region_seen_seq
    claims = []
    rows: list[dict[str, Any]] = []
    written: list[dict[str, Any]] = []
    for fixed_id, bbox in wanted:
        if any(same_box(list(b.bbox), list(bbox)) for b in held):
            continue
        box_id = fixed_id or next_box_id(held, seq=0)
        held.append(_Held(box_id, box4(bbox)))
        state = 'accepted' if validated else 'proposed'
        written.append({'box_id': box_id, 'bbox_norm': list(bbox), 'state': state})
        if validated:
            claims += claim_builders_import.import_box(
                view,
                import_id=ctx.import_id,
                box_id=box_id,
                bbox=box4(bbox),
                state=state,
                region_seq=seq,
                op_id=op_id,
            )
        else:
            rows.append(
                {
                    'item_key': seen.key,
                    'box_id': box_id,
                    'analyser_id': analyser_id,
                    'region_seq': seq,
                    'bbox': list(bbox),
                    'state': state,
                    'score': 1.0,
                    'detector': 'import',
                    'detector_version': ctx.import_id,
                    'source': CANDIDATE_IMPORT,
                    'import_id': uuid.UUID(ctx.import_id),
                }
            )
    if not wanted and negative and validated and not held:
        claims += claim_builders_import.import_region_verdict(
            view, import_id=ctx.import_id, region_seq=seq, op_id=op_id
        )
    results = [ResultWrite('region_boxes', rows)] if rows else []
    return RegionWrite(Act(claims=claims, results=results), written)


@dataclasses.dataclass(frozen=True)
class _Held:
    box_id: str
    bbox: tuple[float, float, float, float]


__all__ = [
    'STANDALONE_BOX_ID',
    'RegionWrite',
    'import_detected_item',
    'region_write',
    'standalone_item',
]
