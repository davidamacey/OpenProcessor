"""A person's box edits as acts on the record.

Each function here returns the builder of one act (:data:`~src.services.record.human.Builder`): it
reads the item as the person saw it (the box list of the fold, read under the item lock), compares
the revision the editor held, and turns the edit into claims with
:mod:`src.domain.claim_builders_region`. The box rules themselves (state transitions, whole-set
verdicts, the diff) are the pure functions of :mod:`src.domain.region_edit_rules`; this module adds
what needs the folded item: ids minted above every id the item ever had, the parent frame, the
stale-revision check and the request validation (:func:`validate_bbox_norm`,
:func:`validate_box_state`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from src.config.region_state import BOX_STATE_ROUTES
from src.domain import claim_builders_region as regions
from src.domain.claims import ClaimError
from src.domain.region_boxes import RegionBox, RegionBoxWriteError, box_seq_floor
from src.domain.region_edit_rules import (
    BOX_MATCH_TOLERANCE,
    BoxEdit,
    same_box as same_stored_box,
    with_state,
)
from src.services.detection.cascade_detect.sanity import crop_norm_to_source_norm
from src.services.record.human import Act


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from src.domain.claim_payloads import Box4
    from src.services.record.human import Builder, Seen


class RegionRevisionConflictError(Exception):
    """The editor's ``expected_region_revision`` is not the item's (wire 409 ``region_conflict``)."""

    def __init__(self, crop_id: str, current: int) -> None:
        super().__init__(f'{crop_id}: region revision is {current}')
        self.crop_id = crop_id
        self.current = current


def same_box(a: Any, b: Any, *, tol: float = BOX_MATCH_TOLERANCE) -> bool:
    """True when ``a`` and ``b`` are both 4-number boxes within ``tol``: the rule of
    :func:`~src.domain.region_edit_rules.same_box` for boxes read from a document, where a value may
    be missing or not a list."""
    if not isinstance(a, list | tuple) or not isinstance(b, list | tuple):
        return False
    try:
        return same_stored_box([float(v) for v in a], [float(v) for v in b], tol=tol)
    except (TypeError, ValueError):
        return False


def validate_bbox_norm(bbox: Sequence[float]) -> None:
    """Raise :class:`RegionBoxWriteError` for an out-of-range or degenerate box."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    for name, v in (('x1', x1), ('y1', y1), ('x2', x2), ('y2', y2)):
        if not 0.0 <= v <= 1.0:
            msg = f'region bbox {name}={v} out of [0, 1] range'
            raise RegionBoxWriteError(msg)
    if x2 <= x1 or y2 <= y1:
        msg = f'region bbox is degenerate: ({x1}, {y1}, {x2}, {y2})'
        raise RegionBoxWriteError(msg)


_BOX_STATE_ROUTES_BY_NAME = {r.route: r.states for r in BOX_STATE_ROUTES}


def validate_box_state(route: str, state: str | None) -> None:
    """Enforce ``BOX_STATE_ROUTES`` (``src/config/region_state.py``) on write, not just serve it on
    ``GET .../regions/statuses``.

    ``route`` is the exact ``BoxStateRoute.route`` string; a route the table does not know is a
    programming error (``ValueError``), never a client-facing 422. ``state=None`` (no state in this
    write) is always fine.
    """
    if state is None:
        return
    try:
        allowed = _BOX_STATE_ROUTES_BY_NAME[route]
    except KeyError as exc:
        msg = f'no BOX_STATE_ROUTES entry for route {route!r}'
        raise ValueError(msg) from exc
    if state not in allowed:
        msg = f'state must be one of {sorted(allowed)} for {route}; got {state!r}'
        raise RegionBoxWriteError(msg)


def parent_to_source_bbox(
    region_in_parent: Sequence[float], parent_bbox_norm: Sequence[float]
) -> Box4:
    """Project a box drawn in the item-crop frame into the source frame through the item's own box.

    Raises :class:`RegionBoxWriteError` when the item has no usable box to project through."""
    px1, py1, px2, py2 = (float(v) for v in parent_bbox_norm)
    if px2 <= px1 or py2 <= py1:
        msg = 'item bbox_norm is degenerate'
        raise RegionBoxWriteError(msg)
    x1, y1, x2, y2 = (float(v) for v in region_in_parent)
    return crop_norm_to_source_norm((x1, y1, x2, y2), (px1, py1, px2, py2))


def shown_boxes(seen: Seen) -> list[RegionBox]:
    """The boxes the person sees now: the folded box list of the item."""
    return [
        RegionBox(
            box_id=b.box_id,
            bbox_norm=tuple(b.bbox),  # type: ignore[arg-type]
            state=b.state,
            score=b.score,
            detector=b.detector,
            detector_version=b.detector_version,
            source=b.source,
            bbox_correct=b.bbox_correct,
            confidence=b.confidence,
            rejection_reason=b.rejection_reason,
            text=b.text,
            text_source=b.text_source,
            text_fold=b.text_fold,
            text_choice=b.text_choice,
            text_disagreement=b.text_disagreement,
            detected_at=b.detected_at,
        )
        for b in seen.fold.boxes
    ]


def box_seq_of(seen: Seen) -> int:
    """The floor a person's new box id is minted above: the one rule the worker uses too
    (:func:`~src.domain.region_boxes.box_seq_floor`), with the boxes shown now."""
    return box_seq_floor(
        seen.inputs.item.box_seq, seen.inputs.claims, (b.box_id for b in seen.fold.boxes)
    )


def _checked(seen: Seen, expected: int | None) -> None:
    if expected is not None and seen.state.region_revision != expected:
        raise RegionRevisionConflictError(seen.view.crop_id, seen.state.region_revision)


NO_ACCEPTED_BOX = (
    'no_accepted_box: no box is proposed or reopenable by a whole-set confirm; '
    'accept false-positive or human-rejected boxes one by one with '
    'PATCH /crops/{crop_id}/regions/{box_id} {"state": "accepted"}, '
    'or undo the earlier edit'
)
"""What a person is told when a whole-set confirm has no box it may settle."""


def _act(make: Callable[[], regions.RegionWrite]) -> Act:
    """The claims of an edit; a payload the claim model refuses is the person's invalid edit."""
    try:
        return Act(claims=make().drafts)
    except (ValidationError, ClaimError) as exc:
        raise RegionBoxWriteError(str(exc)) from exc
    except RegionBoxWriteError as exc:
        if str(exc) == 'no_accepted_box':
            raise RegionBoxWriteError(NO_ACCEPTED_BOX) from exc
        raise


def _edit(raw: Mapping[str, Any], frame: str, seen: Seen) -> BoxEdit:
    bbox = raw.get('bbox_norm')
    if bbox is not None:
        validate_bbox_norm(bbox)
        if frame == 'parent':
            bbox = parent_to_source_bbox(bbox, seen.state.bbox)
        bbox = tuple(float(v) for v in bbox)
    return BoxEdit(raw.get('box_id'), bbox, raw.get('state'), raw.get('text'))


def put_builder(
    requested: Sequence[Mapping[str, Any]],
    *,
    frame: str,
    whole_set_status: str | None,
    expected_revision: int | None,
    op_id: str,
) -> Builder:
    """``PUT /crops/{id}/regions`` and ``PUT /crops/batch_regions``: the full list, as a diff."""

    def build(seen: Seen) -> Act:
        _checked(seen, expected_revision)
        return _act(
            lambda: regions.put_regions(
                seen.view,
                shown_boxes(seen),
                [_edit(r, frame, seen) for r in requested],
                box_seq=box_seq_of(seen),
                region_seq=seen.state.region_seen_seq,
                op_id=op_id,
                whole_set_status=whole_set_status,
            )
        )

    return build


def patch_builder(
    box_id: str,
    *,
    state: str | None,
    text: str | None,
    expected_revision: int | None,
    op_id: str,
) -> Builder:
    """``PATCH /crops/{id}/regions/{box_id}``: one box's state or text, the siblings untouched."""

    def build(seen: Seen) -> Act:
        _checked(seen, expected_revision)
        shown = shown_boxes(seen)
        if box_id not in {b.box_id for b in shown}:
            msg = f'unknown box_id: {box_id!r}'
            raise RegionBoxWriteError(msg)
        return _act(
            lambda: regions.patch_box(
                seen.view,
                shown,
                box_id,
                state=state,
                text=text,
                box_seq=box_seq_of(seen),
                region_seq=seen.state.region_seen_seq,
                op_id=op_id,
            )
        )

    return build


def add_box_builder(bbox_norm: Sequence[float], *, text: str | None, op_id: str) -> Builder:
    """A box a person drew in the source frame (with its text when given), the siblings untouched:
    the list is the boxes shown now plus the new one."""

    def build(seen: Seen) -> Act:
        validate_bbox_norm(bbox_norm)
        shown = shown_boxes(seen)
        edits = [BoxEdit(b.box_id) for b in shown] + [
            BoxEdit(None, tuple(float(v) for v in bbox_norm), None, text)  # type: ignore[arg-type]
        ]
        return _act(
            lambda: regions.put_regions(
                seen.view,
                shown,
                edits,
                box_seq=box_seq_of(seen),
                region_seq=seen.state.region_seen_seq,
                op_id=op_id,
            )
        )

    return build


def batch_state_builder(
    box_ids_by_crop: Mapping[str, Sequence[str]],
    state: str,
    *,
    expected_revisions: Mapping[str, int],
    op_id: str,
) -> Builder:
    """``POST /regions/batch_box_state``: one state on the named boxes of each item."""

    def build(seen: Seen) -> Act:
        crop_id = seen.view.crop_id
        _checked(seen, expected_revisions.get(crop_id))
        shown = shown_boxes(seen)
        named = list(box_ids_by_crop.get(crop_id, ()))
        missing = sorted(set(named) - {b.box_id for b in shown})
        if missing:
            msg = f'unknown box_id(s): {missing!r}'
            raise RegionBoxWriteError(msg)
        return _act(
            lambda: regions.batch_box_state(
                seen.view,
                shown,
                named,
                state,
                box_seq=box_seq_of(seen),
                region_seq=seen.state.region_seen_seq,
                op_id=op_id,
            )
        )

    return build


def status_builder(
    status: str, *, rejection_reason: str | None, expected_revision: int | None, op_id: str
) -> Builder:
    """``PATCH /crops/{id}/region_meta`` and ``POST /regions/batch_status``: a whole-set verdict,
    one state claim for every box of the resulting list."""

    def build(seen: Seen) -> Act:
        _checked(seen, expected_revision)
        return _act(
            lambda: regions.set_region_status(
                seen.view,
                shown_boxes(seen),
                status,
                rejection_reason=rejection_reason,
                box_seq=box_seq_of(seen),
                region_seq=seen.state.region_seen_seq,
                op_id=op_id,
            )
        )

    return build


def reason_builder(reason: str | None, *, expected_revision: int | None, op_id: str) -> Builder:
    """A reason-only ``region_meta`` patch: every rejected box gets the person's reason."""

    def build(seen: Seen) -> Act:
        _checked(seen, expected_revision)
        return _act(
            lambda: regions.set_rejection_reason(
                seen.view,
                shown_boxes(seen),
                reason,
                box_seq=box_seq_of(seen),
                region_seq=seen.state.region_seen_seq,
                op_id=op_id,
            )
        )

    return build


__all__ = [
    'BOX_MATCH_TOLERANCE',
    'RegionRevisionConflictError',
    'add_box_builder',
    'batch_state_builder',
    'box_seq_of',
    'parent_to_source_bbox',
    'patch_builder',
    'put_builder',
    'reason_builder',
    'same_box',
    'shown_boxes',
    'status_builder',
    'validate_bbox_norm',
    'validate_box_state',
    'with_state',
]
