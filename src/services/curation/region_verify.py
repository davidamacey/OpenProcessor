"""Per-box VLM region verification (the ``verify`` action of an assist run).

One region crop is sent to the VLM per stored box that is still open to a
machine verdict. :func:`plan_verify` turns the verdicts into machine rows of the
record (the box rows and the item's re-derived region status); the pack-test
preview still builds its overlay with :func:`verify_regions_update`. Pure, no I/O.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients.occ_locks import is_locked_box
from src.config.region_fields import RegionFields, get_region_fields
from src.config.region_rejection import REJECT_REASON_VERIFIER
from src.config.region_state import RegionStatus
from src.db.repos.results import ResultWrite
from src.domain.region_boxes import RegionBox, boxes_write_fields, derive_status, read_boxes
from src.services.curation.region_box_edits import same_box


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from src.db.repos.region_fp_rows import ItemBoxRow

_VERIFIABLE_STATES = ('proposed', 'accepted')


@dataclass(frozen=True)
class BoxVerdict:
    """The VLM's verdict on one box, with the geometry it was shown (the
    merge drops a verdict whose box moved while the call was in flight)."""

    box_id: str
    bbox_norm: tuple[float, float, float, float]
    is_region: bool
    confidence: str | None
    reason: str | None


def verifiable_boxes(
    src: dict[str, Any], F: RegionFields | None = None, *, box_ids: Collection[str] | None = None
) -> list[RegionBox]:
    """The stored boxes the verifier may judge: ``proposed`` or
    ``accepted``, and never a box a human or an import owns (a locked box is
    never sent for a machine verdict). ``box_ids`` restricts it to those boxes."""
    return [
        b
        for b in read_boxes(src, F)
        if b.state in _VERIFIABLE_STATES
        and not is_locked_box(b)
        and (box_ids is None or b.box_id in box_ids)
    ]


def verify_regions_update(
    current: dict[str, Any],
    verdicts: Sequence[BoxVerdict],
    *,
    now: str,
    pack_stamp: str | None,
    vlm_stamp: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The OCC-merge update for ``verdicts`` against the live ``current``
    doc, or ``{}`` when nothing applies.

    A human verdict on the item that landed while the VLM calls were in
    flight wins outright, and a verdict is dropped when its box is gone,
    has since been locked, or no longer has the geometry it was verified
    at. ``is_region`` accepts the box; otherwise it is rejected with the
    verifier reason. ``region_verified`` follows whether any box is now
    accepted.
    """
    F = get_region_fields()
    if current.get(F.verifier) == 'human' or current.get(F.label_source) == 'human':
        return {}
    by_id = {v.box_id: v for v in verdicts}
    boxes: list[RegionBox] = []
    applied: list[BoxVerdict] = []
    for box in read_boxes(current, F):
        verdict = by_id.get(box.box_id)
        if (
            verdict is None
            or box.state not in _VERIFIABLE_STATES
            or is_locked_box(box)
            or not same_box(box.bbox_norm, verdict.bbox_norm)
        ):
            boxes.append(box)
            continue
        applied.append(verdict)
        boxes.append(
            dataclasses.replace(
                box,
                state='accepted' if verdict.is_region else 'rejected',
                rejection_reason=None if verdict.is_region else REJECT_REASON_VERIFIER,
                bbox_correct=verdict.is_region,
                confidence=verdict.confidence,
            )
        )
    if not applied:
        return {}
    rejected = [v for v in applied if not v.is_region]
    update = dict(boxes_write_fields(boxes, current_src=current, F=F))
    update.update(
        {
            F.status: derive_status(boxes, empty_status=RegionStatus.NO_REGION_BOX).value,
            F.verified: any(b.state == 'accepted' for b in boxes),
            F.reason: (rejected or applied)[0].reason,
            'updated_at': now,
        }
    )
    if pack_stamp is not None:
        update['vlm_prompt_pack'] = pack_stamp
    if vlm_stamp:
        # Which endpoint/model answered (provenance).
        update.update(vlm_stamp)
    return update


@dataclass(frozen=True)
class VerifyPlan:
    writes: list[ResultWrite]
    item_keys: list[int]
    applied: int
    locked: int
    """Verdicts left unwritten: the box is a person's or an import's, is not open to a machine
    verdict any more, moved during the call, or is gone."""


def box_is_owned(row: ItemBoxRow) -> bool:
    """An import wrote the box, or no machine row stands behind it (a person made it): never sent
    for a machine verdict."""
    return row.imported or row.region_seq is None


def box_is_open(row: ItemBoxRow) -> bool:
    """The box may be sent for a machine verdict: ``proposed`` or ``accepted`` and not owned."""
    return row.state in _VERIFIABLE_STATES and not box_is_owned(row)


def plan_verify(
    rows: Sequence[ItemBoxRow], verdicts: Mapping[int, Sequence[BoxVerdict]], analyser_id: int
) -> VerifyPlan:
    """The machine rows of an assist verify: ``verdicts`` is ``{item_key: verdicts}``, ``rows`` the
    boxes of those items as the fold holds them (read under the item locks). A verdict applies to a
    box a machine row stands behind that is still ``proposed`` or ``accepted`` and still has the
    geometry the model was shown; a box a person made, rejected or moved, or an import wrote, is left
    alone and counted in ``locked``. An applied box becomes a row of ``region_boxes`` under the
    verifier's analyser (``accepted``, or ``rejected`` with the verifier reason) and the item's
    region status is derived again from its whole box list and written with the item's own analyser
    (the fold ranks a person's claim above every row written here)."""
    by_item: dict[int, dict[str, ItemBoxRow]] = {}
    for row in rows:
        by_item.setdefault(row.item_key, {})[row.box_id] = row
    box_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    item_keys: list[int] = []
    locked = 0
    for item_key in sorted(verdicts):
        boxes = by_item.get(item_key, {})
        applied: list[BoxVerdict] = []
        for verdict in verdicts[item_key]:
            seen = boxes.get(verdict.box_id)
            if seen is None or not box_is_open(seen) or not same_box(seen.bbox, verdict.bbox_norm):
                locked += 1
                continue
            applied.append(verdict)
        if not applied:
            continue
        item_keys.append(item_key)
        new_state = {v.box_id: 'accepted' if v.is_region else 'rejected' for v in applied}
        for v in applied:
            row = boxes[v.box_id]
            box_rows.append(
                {
                    'item_key': item_key,
                    'box_id': v.box_id,
                    'analyser_id': analyser_id,
                    'region_seq': row.region_seq,
                    'bbox': list(row.bbox),
                    'state': new_state[v.box_id],
                    'rejection_reason': None if v.is_region else REJECT_REASON_VERIFIER,
                    'confidence': v.confidence,
                }
            )
        item_analyser = next(iter(boxes.values())).result_analyser_id
        if item_analyser is not None:
            stubs = [
                RegionBox(
                    box_id=b.box_id,
                    bbox_norm=b.bbox,  # type: ignore[arg-type]
                    state=new_state.get(b.box_id, b.state),
                )
                for b in boxes.values()
            ]
            rejected = [v for v in applied if not v.is_region]
            result_rows.append(
                {
                    'item_key': item_key,
                    'analyser_id': item_analyser,
                    'status': derive_status(stubs, empty_status=RegionStatus.NO_REGION_BOX).value,
                    'verified': any(b.state == 'accepted' for b in stubs),
                    'reason': (rejected or applied)[0].reason,
                }
            )
    writes = [ResultWrite('region_boxes', box_rows)] if box_rows else []
    if result_rows:
        writes.append(ResultWrite('item_region_results', result_rows))
    return VerifyPlan(writes, item_keys, len(box_rows), locked)


__all__ = [
    'BoxVerdict',
    'VerifyPlan',
    'box_is_open',
    'box_is_owned',
    'plan_verify',
    'verifiable_boxes',
    'verify_regions_update',
]
