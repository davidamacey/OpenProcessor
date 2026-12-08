"""Restorable snapshots for the human item edits that are not class writes.

Human class writes snapshot into ``class_id_history`` (see
the claim log). Region edits (confirm, reject,
false positive, box edit, status/text changes) and VLM-suggestion
dismissals snapshot here instead, into one kind-tagged list,
:data:`EDIT_HISTORY_FIELD`:

``{kind, writer, at, restorable, state: {field: value, ...}}``

Why a separate, generalized list rather than more ``class_id_history``
entries or one list per kind:

- ``class_id_history`` is a ``nested`` mapping with class-typed
  properties, is capped with a class-validated exemption, and is served
  verbatim by ``GET /crops/{id}/history`` as class state; region boxes and
  dismissal fields don't fit its schema and would evict class entries.
- Every kind here needs the same thing — snapshot the fields a write
  replaces, then undo step-wise — so one list with a ``kind`` tag shares a
  single stack walker (:func:`find_edit_undo`) and a single mapping
  (``enabled: false``: stored, never indexed; nothing queries into it).

Undo pairs entries per kind like the class undo: a write records the
pre-write state with ``restorable=True``; an undo records the state it
replaced with ``restorable=False``, which cancels the next older
restorable entry of the same kind. Repeated undos step back through
successive edits.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from src.utils.timeutil import now_iso


EDIT_HISTORY_FIELD = 'edit_history'

MAX_EDIT_HISTORY_ENTRIES = 64
"""Drop-oldest cap. Dropping from the old end never orphans a pairing that
matters: an undo record is always newer than the entry it cancels."""


class EditKind(str, Enum):  # noqa: UP042  # (str, Enum) keeps str() and format() as Class.MEMBER; StrEnum would change both
    REGION = 'region'
    VLM_DISMISS = 'vlm_dismiss'
    GEOMETRY = 'geometry'
    PROBE_DISMISS = 'probe_dismiss'


GEOMETRY_WRITER = 'human:geometry'
GEOMETRY_UNDO_WRITER = 'human:geometry_undo'
REGION_UNDO_WRITER = 'human:region_undo'
VLM_DISMISS_UNDO_WRITER = 'human:vlm_dismiss_undo'
PROBE_DISMISS_UNDO_WRITER = 'human:probe_dismiss_undo'

VLM_DISMISS_FIELDS: tuple[str, ...] = (
    'vlm_dismissed_class_id',
    'vlm_dismissed_class_name',
    'vlm_dismissed_at',
)

PROBE_DISMISS_FIELDS: tuple[str, ...] = (
    'probe_dismissed_at',
    'probe_dismissed_class',
    'probe_dismissed_model_version',
)


GEOMETRY_FIELDS: tuple[str, ...] = (
    'bbox_norm',
    'crop_area_norm',
    'geometry_source',
    'detector_bbox_norm',
    'crop_rank_in_image',
    'box_detector',
    'box_detector_version',
)
"""What a box edit replaces. ``geometry_revision`` is not one: a restore is itself a change, so it
moves forward from the stored revision, as ``region_revision`` does."""


REGION_REVISION_BEFORE = 'region_revision_before'
"""Key of a geometry entry's ``state`` holding the ``region_revision`` the edit read: an undo that
restores dropped region boxes is refused when a region write has happened since."""


def geometry_region_fields() -> tuple[str, ...]:
    """The region box list and the summaries a move that dropped boxes rewrites. Only such an edit
    snapshots them, so an undo of a plain move never reverts a later region edit."""
    return (
        'region_boxes',
        'region_count',
        'region_rejected_count',
        'region_max_score',
        'region_rejection_reason',
    )


def with_dropped_regions(
    history: list[dict[str, Any]], current: dict[str, Any]
) -> list[dict[str, Any]]:
    """``history`` whose newest entry also holds the region boxes ``current`` had."""
    newest = history[-1]
    state = {f: current.get(f) for f in geometry_region_fields()}
    state[REGION_REVISION_BEFORE] = int(current.get('region_revision') or 0)
    return [*history[:-1], {**newest, 'state': {**newest['state'], **state}}]


def region_state_fields() -> tuple[str, ...]:
    """Storage names of every region field a human region write can change:
    the item-level region state plus the box list and its summaries, so
    ``POST /crops/{id}/region/undo`` restores the whole prior list. ``region_revision`` and ``region_box_seq`` are never snapshot
    fields (a restore is itself a write that moves the revision forward,
    and the box-id high-water mark never decreases); per-box embeddings
    live in their own field and are keyed by box id, so a restored box
    finds its vector again.
    """
    return (
        'region_status',
        'region_verified',
        'region_verified_at',
        'region_verifier',
        'region_verifier_version',
        'region_validated',
        'region_label_source',
        'region_detected_at',
        'region_rejection_reason',
        'region_boxes',
        'region_count',
        'region_rejected_count',
        'region_max_score',
        'region_set_complete',
    )


def state_fields(kind: EditKind) -> tuple[str, ...]:
    if kind == EditKind.REGION:
        return region_state_fields()
    if kind == EditKind.GEOMETRY:
        return GEOMETRY_FIELDS
    if kind == EditKind.PROBE_DISMISS:
        return PROBE_DISMISS_FIELDS
    return VLM_DISMISS_FIELDS


def record_edit(
    current: dict[str, Any],
    *,
    kind: EditKind,
    writer: str,
    restorable: bool = True,
    now: str | None = None,
) -> list[dict[str, Any]]:
    """The next :data:`EDIT_HISTORY_FIELD` list: ``current``'s ``kind`` state
    appended as one entry. Absent fields are recorded as ``None`` so a
    restore puts the item back exactly (absent == null in the stored item)."""
    history = [e for e in (current.get(EDIT_HISTORY_FIELD) or []) if isinstance(e, dict)]
    history.append(
        {
            'kind': kind.value,
            'writer': writer,
            'at': now or now_iso(),
            'restorable': restorable,
            'state': {f: current.get(f) for f in state_fields(kind)},
        }
    )
    return history[-MAX_EDIT_HISTORY_ENTRIES:]


def find_edit_undo(history: list[Any] | None, kind: EditKind) -> dict[str, Any] | None:
    """The entry holding the state before the most recent not-yet-undone
    ``kind`` edit, or ``None`` when there is nothing to undo."""
    pending_undos = 0
    for entry in reversed(history or []):
        if not isinstance(entry, dict) or entry.get('kind') != kind.value:
            continue
        if not entry.get('restorable'):
            pending_undos += 1
        elif pending_undos == 0:
            return entry
        else:
            pending_undos -= 1
    return None


def restore_edit_state(
    entry: dict[str, Any], kind: EditKind, *, current: dict[str, Any]
) -> dict[str, Any]:
    """Update-doc fields putting back the state recorded in ``entry``.

    ``current`` is the stored doc the restore applies to. A region restore
    is itself a write over the box list, so ``region_revision`` moves
    forward from ``current`` (the stale-edit guard must see an undo as a
    change) -- a snapshot's old revision is never restored. ``region_box_seq``
    is not a snapshot field either, so the id high-water mark never
    decreases and a restored list can't collide with a box added since.
    """
    state = entry.get('state') or {}
    # Only the fields the snapshot recorded: an entry written before a
    # field joined ``state_fields`` says nothing about it, and restoring it
    # as null would erase a value that edit never touched.
    fields = state_fields(kind)
    if kind == EditKind.GEOMETRY:
        fields = (*fields, *geometry_region_fields())
    restored = {f: state[f] for f in fields if f in state}
    if kind == EditKind.REGION:
        restored['region_revision'] = int(current.get('region_revision') or 0) + 1
    elif kind == EditKind.GEOMETRY:
        restored['geometry_revision'] = int(current.get('geometry_revision') or 0) + 1
        if REGION_REVISION_BEFORE in state:
            restored['region_revision'] = int(current.get('region_revision') or 0) + 1
    return restored


__all__ = [
    'EDIT_HISTORY_FIELD',
    'GEOMETRY_UNDO_WRITER',
    'GEOMETRY_WRITER',
    'MAX_EDIT_HISTORY_ENTRIES',
    'PROBE_DISMISS_FIELDS',
    'PROBE_DISMISS_UNDO_WRITER',
    'REGION_REVISION_BEFORE',
    'REGION_UNDO_WRITER',
    'VLM_DISMISS_FIELDS',
    'VLM_DISMISS_UNDO_WRITER',
    'EditKind',
    'find_edit_undo',
    'geometry_region_fields',
    'record_edit',
    'region_state_fields',
    'restore_edit_state',
    'state_fields',
    'with_dropped_regions',
]
