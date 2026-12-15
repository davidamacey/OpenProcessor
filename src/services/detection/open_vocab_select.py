"""Selection and dedup for the full-image SAM 3 pass: one pure function.

:func:`select_open_vocab_hits` is used by the runner that writes items, by
the per-image test route and by the reprocess dry run's accounting, so what
a test shows is what a run keeps. Per target it applies the score floor, the
min/max box area, NMS and the instance cap (the same
:func:`~src.services.detection.region_candidates.select_region_candidates`
the crop stage uses), then a class-agnostic NMS across targets that share a
class name, then the dedup against boxes already on the image:

* a LOCKED existing item (human or imported, see the lock rule) overlapping
  a hit at IoU >= :data:`LOCKED_OVERLAP_IOU`, whatever its class, makes the
  hit ``skipped_locked``: never written, the locked item never edited;
* an existing item of the SAME label at IoU >= ``dedup_iou`` wins
  (``agree_existing``): no duplicate is created. A hit's label is its
  target's class name, or its prompt in discovery mode (no class name); an
  existing item's label is its class name or, for an unlabeled detector
  proposal, the detector's own label (the caller passes it as ``class_name``);
* any other overlap keeps both: a different label, or an existing box with no
  label at all (nothing to agree WITH: two unnamed things are not the same
  thing), so a hit is never lost to a box of a different object.

Pure: no I/O, deterministic for equal inputs. Class identity is by NAME
(:func:`~src.utils.class_names.normalize_class_name`, the one name-equality
rule), never by registry id.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from src.domain.box_overlap import iou
from src.services.detection.geometry import box_area
from src.services.detection.region_candidates import select_region_candidates
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.detection.cascade_detect.candidate import RegionCandidate

#: A locked box this much covered by a hit blocks the hit, whatever its class.
LOCKED_OVERLAP_IOU = 0.8

DropReason = Literal[
    'below_min_score',
    'too_small',
    'too_large',
    'nms',
    'over_max',
    'cross_target_nms',
    'agree_existing',
    'skipped_locked',
]


@dataclass(frozen=True)
class TargetRules:
    """What one target keeps (the numeric part of an ``open_vocab`` target)."""

    prompt: str
    class_name: str
    min_score: float
    min_area_frac: float
    max_area_frac: float
    max_instances: int


@dataclass(frozen=True)
class ExistingBox:
    """A box already on the image. ``locked`` is the lock rule's verdict
    (:data:`~src.db.queries.rerun_locks.ITEM_LOCKED`)."""

    bbox_norm: tuple[float, float, float, float]
    class_name: str | None
    locked: bool
    detector_bbox_norm: tuple[float, float, float, float] | None = None
    """The detector's original box of an item a person moved; a locked item owns it too."""


def locked_overlap(e: ExistingBox, box: tuple[float, float, float, float]) -> bool:
    """``box`` lands on a locked item: on its current box or on the detector box it was moved from."""
    if not e.locked:
        return False
    spots = [e.bbox_norm] + ([e.detector_bbox_norm] if e.detector_bbox_norm else [])
    return any(iou(box, spot) >= LOCKED_OVERLAP_IOU for spot in spots)


@dataclass(frozen=True)
class Hit:
    """One surviving SAM 3 candidate with the target that produced it."""

    candidate: RegionCandidate
    prompt: str
    class_name: str


@dataclass(frozen=True)
class OpenVocabSelection:
    kept: list[Hit]
    dropped: list[tuple[Hit, DropReason]]


def _norm(name: str | None) -> str:
    return normalize_class_name(name or '')


def hit_label(h: Hit) -> str:
    """The one name a hit is deduplicated under: its class name, or its prompt."""
    return _norm(h.class_name or h.prompt)


def _per_target(
    rules: TargetRules, cands: Sequence[RegionCandidate], dedup_iou: float
) -> tuple[list[Hit], list[tuple[Hit, DropReason]]]:
    def hit(c: RegionCandidate) -> Hit:
        return Hit(candidate=c, prompt=rules.prompt, class_name=rules.class_name)

    dropped: list[tuple[Hit, DropReason]] = []
    sized: list[RegionCandidate] = []
    for c in cands:
        area = box_area(c.bbox_norm)
        if area < rules.min_area_frac:
            dropped.append((hit(c), 'too_small'))
        elif area > rules.max_area_frac:
            dropped.append((hit(c), 'too_large'))
        else:
            sized.append(c)
    sel = select_region_candidates(
        sized, min_score=rules.min_score, iou=dedup_iou, max_n=rules.max_instances
    )
    dropped.extend((hit(c), reason) for c, reason in sel.dropped)
    return [hit(c) for c in sel.selected], dropped


def select_open_vocab_hits(
    per_target: Sequence[tuple[TargetRules, Sequence[RegionCandidate]]],
    existing: Sequence[ExistingBox],
    *,
    dedup_iou: float,
) -> OpenVocabSelection:
    """Floor, size, NMS, cap per target; cross-target NMS; dedup vs ``existing``."""
    dropped: list[tuple[Hit, DropReason]] = []
    pooled: list[Hit] = []
    for rules, cands in per_target:
        kept, drops = _per_target(rules, cands, dedup_iou)
        pooled.extend(kept)
        dropped.extend(drops)

    pooled.sort(key=lambda h: (-h.candidate.score, *h.candidate.bbox_norm[:2], h.prompt))
    survivors: list[Hit] = []
    for h in pooled:
        key = hit_label(h)
        if any(
            hit_label(k) == key and iou(h.candidate.bbox_norm, k.candidate.bbox_norm) > dedup_iou
            for k in survivors
        ):
            dropped.append((h, 'cross_target_nms'))
            continue
        survivors.append(h)

    kept_hits: list[Hit] = []
    for h in survivors:
        box = h.candidate.bbox_norm
        key = hit_label(h)
        if any(locked_overlap(e, box) for e in existing):
            dropped.append((h, 'skipped_locked'))
        elif any(
            e.class_name and _norm(e.class_name) == key and iou(box, e.bbox_norm) >= dedup_iou
            for e in existing
        ):
            dropped.append((h, 'agree_existing'))
        else:
            kept_hits.append(h)
    return OpenVocabSelection(kept=kept_hits, dropped=dropped)


__all__ = [
    'LOCKED_OVERLAP_IOU',
    'DropReason',
    'ExistingBox',
    'Hit',
    'OpenVocabSelection',
    'TargetRules',
    'hit_label',
    'locked_overlap',
    'select_open_vocab_hits',
]
