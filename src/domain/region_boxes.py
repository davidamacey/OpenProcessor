"""Per-item region-box list: the single storage abstraction.

Regions are always a list per item. N=1 is a list of one — there is no
separate "single box" code path.

This module is pure (no I/O): every reader/writer routes
through :func:`read_boxes` / :func:`boxes_write_fields` so the list, the
item-level summary fields (``region_count``, ``region_revision``, …) and
the nested query path can never disagree.

Scope note: this pass implements the core primitives only (storage
element, read/write, id assignment, status derivation, nested-query
helpers). It does NOT wire the worker pipeline, VLM overlay, human edit
routes, migration or embeddings through this module yet — see the final
handback report for the full list of what remains.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Protocol

from src.config.region_rejection import REJECT_REASON_HUMAN
from src.config.region_source import CANDIDATE_IMPORT
from src.config.region_state import RegionStatus


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from src.domain.claims import Claim


BOX_STATES: tuple[str, ...] = (
    'proposed',
    'accepted',
    'rejected',
    RegionStatus.FALSE_POSITIVE.value,
)


Box4 = tuple[float, float, float, float]


def box4(values: Iterable[float]) -> Box4:
    """``values`` as the four-number box ``(x1, y1, x2, y2)``; any other length is a ``ValueError``."""
    x1, y1, x2, y2 = values
    return float(x1), float(y1), float(x2), float(y2)


@dataclass(frozen=True)
class RegionBox:
    """One element of the ``region_boxes`` nested list.

    Element keys are fixed strings —
    the list is new, so no deployment has legacy names for them.
    """

    box_id: str
    bbox_norm: Box4
    state: str
    score: float | None = None
    detector: str | None = None
    detector_version: str | None = None
    source: str | None = None
    bbox_correct: bool | None = None
    confidence: str | None = None
    rejection_reason: str | None = None
    text: str | None = None
    text_raw: str | None = None
    text_source: str | None = None
    text_frame: str | None = None
    text_norm: str | None = None
    text_fold: str | None = None
    text_confidence: float | None = None
    text_conf_char_min: float | None = None
    text_reader: str | None = None
    text_reader_version: str | None = None
    #: A vote over the frames of one object: its confidence tier, the frames voting, the frames
    #: agreeing with the winner and the id of the vote. Null on a reading no vote made.
    text_tier: str | None = None
    text_frames: int | None = None
    text_frames_agree: int | None = None
    text_vote_id: str | None = None
    text_vlm: str | None = None
    text_ocr: str | None = None
    text_choice: str | None = None
    text_vlm_invalid: str | None = None
    text_disagreement: bool | None = None
    cluster_partition_id: str | None = None
    cluster_uid: str | None = None
    cluster_state: str | None = None
    cluster_score: float | None = None
    cluster_margin: float | None = None
    cluster_assigned_by: str | None = None
    detected_at: str | None = None

    def to_doc(self) -> dict[str, Any]:
        """The nested-list element dict, as stored."""
        doc = {name: getattr(self, name) for name in _BOX_FIELD_NAMES}
        doc['bbox_norm'] = list(doc['bbox_norm'])
        return doc

    @classmethod
    def from_doc(cls, doc: dict[str, Any]) -> RegionBox:
        kwargs = {k: v for k, v in doc.items() if k in _BOX_FIELD_NAME_SET}
        bbox = kwargs.get('bbox_norm')
        if bbox is not None:
            kwargs['bbox_norm'] = tuple(bbox)
        return cls(**kwargs)


_BOX_FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in fields(RegionBox))
_BOX_FIELD_NAME_SET = frozenset(_BOX_FIELD_NAMES)


def read_boxes(src: dict[str, Any]) -> list[RegionBox]:
    """Every reader goes through this. Order as stored."""
    raw = src.get('region_boxes') or []
    return [RegionBox.from_doc(d) for d in raw]


def region_box_display_name(box: RegionBox, *, slot_label: str, ordinal: int) -> str:
    """The name a region box is drawn with: the text read from it, else ``<slot label> <n>``
    where ``n`` is its 1-based place in the item's list."""
    return box.text or f'{slot_label} {ordinal}'


def accepted(boxes: Sequence[RegionBox]) -> list[RegionBox]:
    return [b for b in boxes if b.state == 'accepted']


class _HasBoxId(Protocol):
    """Structural type for :func:`next_box_id` -- anything naming a
    ``box_id`` (a real :class:`RegionBox`, or a lightweight id-only stand-in
    a caller builds while assigning ids to a batch of fresh candidates).

    ``box_id`` is a ``@property`` (not a plain attribute) so a concrete
    class's ``box_id: str`` field satisfies it covariantly -- mypy checks
    a plain Protocol attribute invariantly, which a `list[Concrete]` built
    from several concrete classes never satisfies.
    """

    @property
    def box_id(self) -> str: ...


def box_id_number(box_id: str | None) -> int:
    """``N`` of a ``b<N>`` box id; 0 for anything else."""
    digits = box_id[1:] if box_id and box_id.startswith('b') else ''
    return int(digits) if digits.isdigit() else 0


def box_seq_floor(box_seq: int, claims: Iterable[Claim], shown: Iterable[str] = ()) -> int:
    """The highest box number an item has ever had: its ``box_seq``, every box id its claim log names
    (a withdrawn or deleted box too) and the ``shown`` ids. A person's edit does not write
    ``items.box_seq``, so the person's edits and the worker both mint above this one floor and an id
    is never reused."""
    return max(
        [
            box_seq,
            *(box_id_number(c.subject.box_id) for c in claims),
            *(box_id_number(box_id) for box_id in shown),
        ]
    )


def next_box_id(existing: Iterable[_HasBoxId], *, seq: int) -> str:
    """``b{max(region_box_seq, max existing id) + 1}``.

    Never reused within an item, including after deletes — the
    high-water mark (``seq``) only ever grows, it is not derived solely
    from what currently exists.
    """
    return f'b{max([seq, *(box_id_number(b.box_id) for b in existing)]) + 1}'


@dataclass(frozen=True)
class _IdOnly:
    """Structural stand-in satisfying :class:`_HasBoxId` -- lets
    :func:`next_box_id` / :func:`finalize_box_ids` walk ids already spoken
    for (stored boxes plus ones assigned earlier in the same call) without
    needing a full :class:`RegionBox`."""

    box_id: str


# A fresh candidate box's
# REAL id (``b<N>``) is only safe to mint against the CURRENT stored
# ``region_box_seq`` high-water mark, which is only known at write time
# (inside the bulk-writer's OCC merge, which re-reads the live doc
# immediately before writing -- see ``bulk_writer._merge``). Minting a
# real id at task-processing time off a possibly-stale fetch-time
# snapshot let a concurrent write's ids collide.
# A placeholder is assigned instead at candidate-resolution time and
# swapped for a real id in :func:`finalize_box_ids`, called from the
# merge closure. Never matches ``b<digits>`` or a human/real box id.
_PLACEHOLDER_PREFIX = '\x00pending:'


def new_box_placeholder(index: int) -> str:
    """A temporary id for a fresh (not yet persisted) candidate box.

    ``index`` only needs to be unique within the same candidate list
    (multiple fresh boxes in one pass) -- see the module docstring above
    :data:`_PLACEHOLDER_PREFIX`.
    """
    return f'{_PLACEHOLDER_PREFIX}{index}'


def finalize_box_ids(
    boxes: Sequence[RegionBox], *, existing: Iterable[_HasBoxId], seq: int
) -> list[RegionBox]:
    """Replace every placeholder id in ``boxes`` with a real one minted
    against the CURRENT ``seq`` high-water mark.

    ``existing`` is the live stored box list (read fresh, immediately
    before this call) so a real id already spoken for -- by a box this
    pass never touched, including one a concurrent human write just
    added -- is never reused. Boxes that already carry a real id
    (re-verified from a stored ``proposed`` box) pass through
    unchanged and also claim their id against ``existing`` for the rest
    of this call's minting.
    """
    assigned: list[_HasBoxId] = list(existing)
    result: list[RegionBox] = []
    for box in boxes:
        finalized = box
        if box.box_id.startswith(_PLACEHOLDER_PREFIX):
            finalized = dataclasses.replace(box, box_id=next_box_id(assigned, seq=seq))
        assigned.append(_IdOnly(box_id=finalized.box_id))
        result.append(finalized)
    return result


def stale_verdict_ids(
    stored: Sequence[RegionBox],
    new: Sequence[RegionBox],
    baseline: Sequence[RegionBox] | None,
) -> frozenset[str]:
    """Ids of boxes in ``new`` whose verdict must be dropped because a human
    changed that box after the pass read ``baseline``: moved or edited it
    (it differs in ``stored``) or deleted it (in ``baseline``, gone from
    ``stored``). Only ids ``baseline`` knows are checked; a fresh detection
    minted this pass is never stale. One rule, used by the merge and by the
    caller that must also drop the item-level fields of a dropped verdict."""
    if not baseline:
        return frozenset()
    base_by_id = {b.box_id: b for b in baseline}
    stored_by_id = {b.box_id: b for b in stored}
    return frozenset(
        b.box_id
        for b in new
        if b.box_id in base_by_id and stored_by_id.get(b.box_id) != base_by_id[b.box_id]
    )


def merge_boxes_for_write(
    stored: Sequence[RegionBox],
    new: Sequence[RegionBox],
    *,
    baseline: Sequence[RegionBox] | None = None,
) -> list[RegionBox]:
    """Merge this pass's resolved ``new`` boxes back into the item's full
    ``stored`` list, in stored order.

    A stored box this pass touched (its id appears in ``new``) is
    replaced in place; any stored box this pass never sent to the VLM --
    a sibling in another state (already accepted/rejected/false_positive,
    or a second ``proposed`` box this pass didn't select) -- is carried
    through unchanged, never silently dropped. A box in ``new`` with no
    stored counterpart (this pass's own fresh detection) is appended, in
    ``new``'s order. ``stored`` empty (the common fresh-detection case --
    no prior box list at all) is a pure replace.

    ``baseline`` (M1 residual / R-M3 fix, 2026-09-27 re-review): the
    snapshot of ``stored`` this pass actually READ before sending its
    candidates to the VLM (``_ItemTask.stored_boxes``, fetch-time). If a
    box a candidate in ``new`` targets has since changed in ``stored``
    (a human moved it) relative to that snapshot, the human's newer
    state wins -- this pass's verdict for that box id is dropped and the
    CURRENT ``stored`` copy passes through untouched instead of being
    overwritten with geometry the VLM verified against a version that no
    longer exists. If the box has since been DELETED from ``stored``
    entirely (present in ``baseline``, absent from ``stored``), it is not
    resurrected by appending ``new``'s entry for it. Only checked for ids
    ``baseline`` actually knows about -- a box neither this pass nor
    ``baseline`` has ever seen (a genuinely fresh detection minted this
    same pass) is unaffected and appended as before. ``baseline=None``
    (the default) disables the guard entirely -- existing callers that
    never pass it keep the pre-fix behaviour.
    """
    stale = stale_verdict_ids(stored, new, baseline)
    remaining = {b.box_id: b for b in new}
    merged: list[RegionBox] = []
    for s in stored:
        candidate = remaining.pop(s.box_id, None)
        # A stale verdict keeps the human's current state; a box a human
        # deleted (stale and absent from `stored`) is not resurrected below.
        merged.append(s if candidate is None or s.box_id in stale else candidate)
    merged.extend(b for b in new if b.box_id in remaining and b.box_id not in stale)
    return merged


def has_human_text(box: RegionBox | None) -> bool:
    """A human typed this box's text (an explicit empty text counts: it is a
    human reading of "no text"). No machine reader may replace it."""
    return box is not None and box.text_source == 'human'


def is_human_owned(box: RegionBox) -> bool:
    """True if a human created this box OR explicitly acted on it.

    ``source == 'human'`` alone only covers a box a human CREATED (``PUT
    .../regions`` with ``box_id: null``). A human's per-box verdict on a
    MACHINE-created box, via ``PATCH .../regions/{box_id}`` or ``POST
    /regions/batch_box_state``, leaves ``source``/``detector`` exactly as
    they were. The traces are the stamps those write paths set: ``rejection_reason=
    REJECT_REASON_HUMAN`` for a reject (matching :func:`boxes_with_status`'s
    whole-set path) and ``text_source='human'`` for a human-typed
    transcription (an explicit empty human text counts: it is a human
    reading of "no text"). A human ACCEPT of a machine box leaves no
    per-box trace, so the box is NOT human-owned here; the item-level
    ``validated`` flag is what protects an accepted set. Both
    :func:`~scripts.curation.worker.bulk_writer._merge` (fresh-detection
    replace-machine/keep-human) and :func:`region_requeue.apply_requeue`
    (``clear_detection``'s box drop) key their "never a human's" guarantee
    off this, not the narrower ``source`` check alone.
    """
    return (
        box.source == 'human' or box.rejection_reason == REJECT_REASON_HUMAN or has_human_text(box)
    )


def is_locked_box(box: RegionBox) -> bool:
    """True when no automated writer may touch the box: a person made, rejected or typed it
    (:func:`is_human_owned`), or a dataset import wrote it and it is not a mere suggestion (a
    ``label_trust: suggestion`` import writes ``proposed`` boxes, which the machine pipeline may
    replace)."""
    return is_human_owned(box) or (box.source == CANDIDATE_IMPORT and box.state != 'proposed')


def expand_box(
    bbox_in_crop: tuple[float, float, float, float], margin: float
) -> tuple[float, float, float, float]:
    """Return an axis-aligned expansion of ``bbox_in_crop`` by ``margin``.

    ``margin=1.8`` means the resulting box is 1.8x the original size,
    centered on the same point, clipped to ``[0, 1]``.
    """
    x1, y1, x2, y2 = bbox_in_crop
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    hw = (x2 - x1) * 0.5 * margin
    hh = (y2 - y1) * 0.5 * margin
    return (
        max(0.0, cx - hw),
        max(0.0, cy - hh),
        min(1.0, cx + hw),
        min(1.0, cy + hh),
    )


def derive_status(boxes: Sequence[RegionBox], *, empty_status: RegionStatus) -> RegionStatus:
    """Item status from the box list, in a fixed precedence order."""
    if any(b.state == 'accepted' for b in boxes):
        return RegionStatus.DETECTED
    if any(b.state == RegionStatus.FALSE_POSITIVE.value for b in boxes):
        return RegionStatus.FALSE_POSITIVE
    if any(b.state == 'proposed' for b in boxes):
        return RegionStatus.PENDING_VERIFICATION
    if any(b.state == 'rejected' for b in boxes):
        return RegionStatus.VERIFY_REJECTED
    return empty_status


_UNCHANGED = object()


def _best(boxes: Sequence[RegionBox]) -> RegionBox | None:
    if not boxes:
        return None
    return max(boxes, key=lambda b: b.score if b.score is not None else -1.0)


def boxes_write_fields(
    boxes: Sequence[RegionBox],
    *,
    current_src: dict[str, Any] | None = None,
    set_complete: Any = _UNCHANGED,
) -> dict[str, Any]:
    """The update-doc fields every box writer sets.

    ``current_src`` is the OCC-read ``_source`` every writer already
    holds; it supplies the current ``region_revision`` / ``region_box_seq``
    high-water marks (both default to 0 when absent). ``region_revision``
    advances on every call: it is the token an open editor's
    ``expected_region_revision`` is checked against.

    Also (re)computes the item-level ``rejection_reason`` on *every* call
    (see below), so it can't go stale on any writer: per-box PATCH, ``PUT
    .../regions``, ``POST regions/batch_box_state``, requeue, the worker.
    """
    current_src = current_src or {}

    scores = [b.score for b in boxes if b.score is not None]
    current_seq = int(current_src.get('region_box_seq') or 0)
    max_id_seen = 0
    for b in boxes:
        if b.box_id and b.box_id.startswith('b'):
            try:
                max_id_seen = max(max_id_seen, int(b.box_id[1:]))
            except ValueError:
                continue

    doc: dict[str, Any] = {
        'region_boxes': [b.to_doc() for b in boxes],
        'region_count': sum(1 for b in boxes if b.state == 'accepted'),
        'region_rejected_count': sum(1 for b in boxes if b.state == 'rejected'),
        'region_max_score': max(scores) if scores else None,
        'region_revision': int(current_src.get('region_revision') or 0) + 1,
        'region_box_seq': max(current_seq, max_id_seen),
    }
    # `rejection_reason` mirrors the highest-scoring REJECTED box, but only
    # when the item has no accepted or false_positive box:
    # such an item is `detected`/`false_positive`, not rejected, and must not
    # carry a rejection reason from a rejected sibling box -- that would
    # make the labeler render a red "Rejection" row on an item that
    # actually needs human confirmation.
    has_live_box = any(b.state in ('accepted', RegionStatus.FALSE_POSITIVE.value) for b in boxes)
    rejected_rep = _best([b for b in boxes if b.state == 'rejected'])
    doc['region_rejection_reason'] = (
        rejected_rep.rejection_reason if (not has_live_box and rejected_rep) else None
    )
    if set_complete is not _UNCHANGED:
        doc['region_set_complete'] = set_complete
    return doc


class RegionBoxWriteError(ValueError):
    """A human box write the request can't satisfy (422)."""


__all__ = [
    'BOX_STATES',
    'Box4',
    'RegionBox',
    'RegionBoxWriteError',
    'accepted',
    'box4',
    'box_id_number',
    'box_seq_floor',
    'boxes_write_fields',
    'derive_status',
    'expand_box',
    'finalize_box_ids',
    'has_human_text',
    'is_human_owned',
    'is_locked_box',
    'merge_boxes_for_write',
    'new_box_placeholder',
    'next_box_id',
    'read_boxes',
]
