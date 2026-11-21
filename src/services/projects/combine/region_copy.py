"""Where the items of a region class go in the target (D-Q5, projects plan section 6).

A source class mapped to ``region`` stops being an item class: each of its items becomes a box on
the smallest target item that holds it (:func:`parent_of`), or a standalone region item when no
item does or the parent's region set is a person's, an import's or a source-validated one. Pure:
:func:`place_regions` is given the parents as :class:`Parent` and returns the claims, the
``region_boxes`` rows and the standalone items to write.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.config.region_source import CANDIDATE_IMPORT
from src.domain.claim_builders import ItemView
from src.domain.claim_builders_combine import (
    combine_actor,
    combine_region_box,
    combine_standalone_item,
)
from src.domain.claim_payloads import Origin
from src.domain.region_boxes import next_box_id
from src.services.curation.dataset_import.region_labels import person_owns
from src.services.curation.region_box_edits import same_box
from src.services.detection.geometry import box_area


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    from src.domain.claim_kinds import ActorKind
    from src.domain.claims import ClaimDraft
    from src.services.projects.combine.source import SourceItem
    from src.services.record.human import Seen

COMBINE_DETECTOR = 'combine'
"""The detector name of a proposed box a combine brings (an analyser of kind ``import``)."""
STANDALONE_BOX_ID = 'b1'
DEFAULT_CONTAINMENT = 0.9
"""How much of a region box a parent must hold to be its parent."""
Box = tuple[float, float, float, float]


def contained(inner: Box, outer: Box) -> float:
    """The share of ``inner``'s area that lies inside ``outer``."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = box_area(inner)
    return (ix * iy) / area if area > 0 else 0.0


def parent_of[T](
    box: Box,
    parents: Sequence[T],
    containment: float,
    *,
    frame: Callable[[T], Box],
    ident: Callable[[T], str],
) -> T | None:
    """The smallest parent (``frame`` gives its box, ``ident`` its id) that holds at least
    ``containment`` of ``box``; equal areas go to the lower id."""
    fits = [p for p in parents if contained(box, frame(p)) >= containment]
    if not fits:
        return None
    return min(fits, key=lambda p: (box_area(frame(p)), ident(p)))


@dataclass
class Parent:
    """A target item that may take region boxes, as the page sees it."""

    view: ItemView
    held: list[tuple[str, Box]]
    """``(box id, box)`` of every box the parent holds (a box placed on it by this call joins)."""
    locked: bool
    """A person's or an import's region work is on it, or its source's region set was validated:
    it takes no box."""
    region_seq: int
    """The parent's ``region_seen_seq``: what a box claim on it must say."""
    reserved: tuple[str, ...] = ()
    """Box ids already spoken for (a carried claim names them) that no box shows yet."""

    @property
    def crop_id(self) -> str:
        return self.view.crop_id

    @property
    def bbox(self) -> Box:
        return self.view.bbox


def parent_of_seen(
    seen: Seen, *, source: SourceItem | None, reserved: Sequence[str] = ()
) -> Parent:
    """A target item as a parent. ``source`` is the source item a new copy came from: when its
    region set was validated or complete, the copy keeps it and takes no box."""
    kept = source is not None and bool(
        source.state.region_validated or source.state.region_set_complete
    )
    return Parent(
        view=seen.view,
        held=[(b.box_id, b.bbox) for b in seen.fold.boxes],
        locked=person_owns(seen) or kept,
        region_seq=seen.state.region_seen_seq,
        reserved=tuple(reserved),
    )


@dataclass(frozen=True)
class RegionContext:
    job_id: str
    source_slug: str
    op_id: str
    analyser_id: int
    """The combine's ``import``-kind analyser of a proposed box."""
    containment: float = DEFAULT_CONTAINMENT


@dataclass(frozen=True)
class Standalone:
    """A region item no parent takes: an item of its own with one box."""

    view: ItemView
    """Its crop id is the source's, its box the source item's."""


@dataclass
class RegionPlan:
    claims: dict[str, list[ClaimDraft]] = field(default_factory=dict)
    """Claims by the crop id of the item they are on (a parent, or a standalone item)."""
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    """``region_boxes`` rows (proposed boxes) by the crop id of the item, without ``item_key``."""
    standalone: list[Standalone] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)


def _proposed_row(box_id: str, bbox: Box, region_seq: int, ctx: RegionContext) -> dict[str, Any]:
    return {
        'box_id': box_id,
        'analyser_id': ctx.analyser_id,
        'region_seq': region_seq,
        'bbox': list(bbox),
        'state': 'proposed',
        'score': 1.0,
        'detector': COMBINE_DETECTOR,
        'detector_version': ctx.job_id,
        'source': CANDIDATE_IMPORT,
        'import_id': None,
    }


class _Held:
    def __init__(self, box_id: str) -> None:
        self.box_id = box_id


def place_regions(
    items: Sequence[SourceItem],
    parents: Sequence[Parent],
    *,
    photo_key: int,
    frame: int,
    image_id: str,
    ctx: RegionContext,
) -> RegionPlan:
    """Place each region-class item of one photo. A box the parent already holds (the same place)
    is counted and not written, so a page redone adds nothing; a validated item becomes an
    accepted box claim, any other a ``proposed`` row, as the import writes its own."""
    plan = RegionPlan()
    actor = combine_actor(ctx.job_id, ctx.source_slug)
    for item in items:
        bbox = _box_of(item)
        parent = parent_of(
            bbox, parents, ctx.containment, frame=lambda p: p.bbox, ident=lambda p: p.crop_id
        )
        if parent is not None and any(same_box(b, bbox) for _, b in parent.held):
            plan.counts['regions_already_present'] += 1
            continue
        if parent is None or parent.locked:
            _standalone(plan, item, bbox, photo_key, frame, image_id, actor, ctx)
            continue
        ids = [_Held(i) for i, _ in parent.held] + [_Held(i) for i in parent.reserved]
        box_id = next_box_id(ids, seq=0)
        parent.held.append((box_id, bbox))
        _write_box(plan, parent.view, box_id, bbox, parent.region_seq, item, actor, ctx)
        plan.counts['regions_attached'] += 1
    return plan


def _box_of(item: SourceItem) -> Box:
    x1, y1, x2, y2 = item.state.bbox
    return (x1, y1, x2, y2)


def _validator(item: SourceItem) -> ActorKind | None:
    """Who validated a region item in its source: the decider of its live class claim."""
    if not item.validated:
        return None
    decided = next((c for c in item.claims if c.claim_id == item.state.class_claim_id), None)
    return None if decided is None else decided.decider


def _write_box(
    plan: RegionPlan,
    view: ItemView,
    box_id: str,
    bbox: Box,
    region_seq: int,
    item: SourceItem,
    actor: str,
    ctx: RegionContext,
) -> None:
    if item.validated:
        plan.claims.setdefault(view.crop_id, []).extend(
            combine_region_box(
                view,
                actor=actor,
                box_id=box_id,
                bbox=bbox,
                state='accepted',
                region_seq=region_seq,
                op_id=ctx.op_id,
                decider=_validator(item),
            )
        )
    else:
        plan.rows.setdefault(view.crop_id, []).append(_proposed_row(box_id, bbox, region_seq, ctx))


def _standalone(
    plan: RegionPlan,
    item: SourceItem,
    bbox: Box,
    photo_key: int,
    frame: int,
    image_id: str,
    actor: str,
    ctx: RegionContext,
) -> None:
    view = ItemView(crop_id=item.keys.crop_id, photo_key=photo_key, frame=frame, bbox=bbox)
    origin = Origin(project=ctx.source_slug, crop_id=item.keys.crop_id, image_id=image_id)
    plan.claims.setdefault(view.crop_id, []).extend(
        combine_standalone_item(view, actor=actor, origin=origin, op_id=ctx.op_id)
    )
    _write_box(plan, view, STANDALONE_BOX_ID, bbox, 0, item, actor, ctx)
    plan.standalone.append(Standalone(view))
    plan.counts['regions_standalone'] += 1


__all__ = [
    'COMBINE_DETECTOR',
    'DEFAULT_CONTAINMENT',
    'Parent',
    'RegionContext',
    'RegionPlan',
    'Standalone',
    'contained',
    'parent_of',
    'parent_of_seen',
    'place_regions',
]
