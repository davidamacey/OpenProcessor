"""VLM class answers -> item updates, and recording an attempt with no class.

``class_source='vlm_unmatched'`` means "the VLM answered a label that is not
in the registry" -- it carries that label in ``vlm_raw_class`` for registry
growth. A reply with *no* label (empty, ``null``, ``-1``, an out-of-range
index, or no parseable entry at all) is a different outcome: nothing was
learned about the item's class, so its class fields -- a proposal's
proposal source, a classifier's label and provenance -- stay exactly as they
were. The attempt itself is recorded instead:

* ``vlm_class_attempted_at`` -- when a VLM was last asked for this item's
  class (any outcome).
* ``vlm_class_empty_reason`` -- why that attempt gave no class
  (:class:`EmptyClassReason`); cleared (``null``) when an attempt does
  produce an answer.

Review queues find the empty attempts by the reason field, and the VLM
selectors skip items whose last attempt was empty within
:data:`EMPTY_ANSWER_RETRY_WINDOW` so they are not re-asked in a hot loop.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from src.config.vlm_class_attempt import VLM_CLASS_ATTEMPTED_AT_FIELD, VLM_CLASS_EMPTY_REASON_FIELD
from src.domain.history import record_class_snapshot


if TYPE_CHECKING:
    from src.services.labeling.vlm_models import VlmClassPrediction


EMPTY_ANSWER_RETRY_WINDOW = timedelta(hours=24)
"""How long an item whose VLM class attempt came back empty stays out of
the VLM selectors before it is eligible to be asked again."""


class EmptyClassReason(StrEnum):
    """Why a VLM class attempt produced no class."""

    NO_ANSWER = 'no_answer'
    """The reply had no class (empty, ``null``, or the class omitted)."""
    NO_MATCH = 'no_match'
    """The VLM said no catalog class fits (``-1`` / ``__new__`` with no
    proposed name) without naming an alternative."""
    INVALID_INDEX = 'invalid_index'
    """A class index outside the catalog it was shown."""
    UNPARSEABLE = 'unparseable'
    """The reply held no usable entry for this item."""


def class_attempt_fields(now: str, reason: EmptyClassReason | None = None) -> dict[str, Any]:
    """The attempt marker every VLM class write carries.

    ``reason=None`` (the attempt produced an answer) writes an explicit
    ``null`` so a later successful attempt clears an earlier empty one.
    """
    return {
        VLM_CLASS_ATTEMPTED_AT_FIELD: now,
        VLM_CLASS_EMPTY_REASON_FIELD: reason.value if reason is not None else None,
    }


def empty_answer_reason_for_index(class_id: int | None, n_classes: int) -> EmptyClassReason:
    """Reason for a combined reply whose ``class_id`` does not pick a class."""
    if class_id is None:
        return EmptyClassReason.NO_ANSWER
    if class_id < 0:
        return EmptyClassReason.NO_MATCH
    if class_id >= n_classes:
        return EmptyClassReason.INVALID_INDEX
    msg = f'class_id {class_id} picks a class; it is not an empty answer'
    raise ValueError(msg)


def recent_empty_answer_clause(now: datetime | None = None) -> dict[str, Any]:
    """Query clause matching items whose last VLM class attempt was empty
    and happened within :data:`EMPTY_ANSWER_RETRY_WINDOW` -- for a
    selector's ``must_not``."""
    cutoff = ((now or datetime.now(UTC)) - EMPTY_ANSWER_RETRY_WINDOW).isoformat()
    return {
        'bool': {
            'filter': [
                {'exists': {'field': VLM_CLASS_EMPTY_REASON_FIELD}},
                {'range': {VLM_CLASS_ATTEMPTED_AT_FIELD: {'gte': cutoff}}},
            ]
        }
    }


NEW_CLASS_SENTINEL = '__new__'


def prediction_empty_reason(pred: VlmClassPrediction) -> EmptyClassReason | None:
    """Why a batch class prediction carries no class answer; ``None`` when
    it does. A prediction whose call never completed
    (``failure='request_failed'``) is not an answer at all -- callers skip
    it before asking."""
    if pred.failure == 'unparseable':
        return EmptyClassReason.UNPARSEABLE
    name = pred.class_name.strip()
    if not name:
        return EmptyClassReason.NO_ANSWER
    if name == NEW_CLASS_SENTINEL and not pred.proposed_class:
        return EmptyClassReason.NO_MATCH
    return None


def with_class_snapshot(
    update: dict[str, Any], current: dict[str, Any], *, writer: str
) -> dict[str, Any]:
    """``update`` plus a restorable pre-write class snapshot when it
    changes the class (any ``class_source`` write); unchanged otherwise."""
    if 'class_source' not in update:
        return update
    return {
        **update,
        'class_id_history': record_class_snapshot(current, writer=writer, restorable=True),
    }


__all__ = [
    'EMPTY_ANSWER_RETRY_WINDOW',
    'NEW_CLASS_SENTINEL',
    'EmptyClassReason',
    'class_attempt_fields',
    'empty_answer_reason_for_index',
    'prediction_empty_reason',
    'recent_empty_answer_clause',
    'with_class_snapshot',
]
