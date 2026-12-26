"""The rows a VLM answer becomes on the record (pure, no I/O).

One builder per row shape, so every writer (the label batch, the VLM worker's combined reply,
auto-label, assist runs) stores the same thing: a ``class_opinions`` row of source ``vlm``
(:func:`opinion_row`, built from a batch reply by :func:`prediction_opinion` and from a combined
reply by :func:`combined_opinion`) and an ``assist_answers`` row (:func:`assist_answer_row`).
An opinion never undoes a person's decision: the fold ranks it below a claim (15a 4.2), so these
builders carry no lock logic.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.db.repos.vlm_work import database_clock
from src.domain.fold_class import _VLM_WIRE_SOURCE
from src.domain.ingest_class_sources import OPEN_VOCAB_TARGET_CLASS_SOURCE
from src.domain.wire_ids import parse_dashed
from src.services.curation.class_sources import unmatched_class_clear
from src.services.curation.vlm_class_attempt import (
    NEW_CLASS_SENTINEL,
    EmptyClassReason,
    class_attempt_fields,
    empty_answer_reason_for_index,
    prediction_empty_reason,
)
from src.services.detection.cascade_detect.sanity import class_provenance
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from src.services.curation.assist.slot_write import RunMeta
    from src.services.labeling.vlm_models import (
        AttributeValue,
        VlmClassPrediction,
        VlmCombinedReply,
    )

AnalyserKey = tuple[str, str, str]
"""``(kind, name, version)`` as ``get_or_create_analyser`` takes it."""

VLM_ANALYSER_VERSION = '1'
COMBINED_VIA = 'combined'


def opinion_row(
    *,
    outcome: str,
    class_name: str | None = None,
    class_id_hint: int | None = None,
    confidence_cat: str | None = None,
    raw_label: str | None = None,
    raw_class: str | None = None,
    proposed_class: str | None = None,
    empty_reason: str | None = None,
    via: str | None = None,
) -> dict[str, Any]:
    """The ``class_opinions`` row of one VLM answer, without ``item_key`` and ``analyser_id``.

    ``created_at`` is the database clock on every write, an empty re-ask included: it is the attempt
    time the selections read for the retry window, so a re-ask must move it.
    """
    return {
        'source': 'vlm',
        'class_name': class_name,
        'class_id_hint': class_id_hint,
        'outcome': outcome,
        'confidence_cat': confidence_cat,
        'raw_label': raw_label,
        'raw_class': raw_class,
        'proposed_class': proposed_class,
        'empty_reason': empty_reason,
        'via': via,
        'created_at': database_clock(),
    }


def prediction_opinion(
    pred: VlmClassPrediction,
    *,
    name_to_id: Mapping[str, int],
    resolve: Callable[..., str | None],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """``(row, new_class_proposal)`` for one batch reply.

    ``row`` is ``None`` when the call never completed (``failure='request_failed'``): that is not an
    answer. ``resolve(raw, confidence=...)`` maps a reply onto a registry name. An empty answer
    records no raw label: a reply excerpt such as ``"]"`` is not a label and would pollute the
    raw-label aggregation.
    """
    if pred.failure == 'request_failed':
        return None, None
    empty = prediction_empty_reason(pred)
    if empty is not None:
        return opinion_row(outcome='empty', empty_reason=empty.value), None
    is_new = pred.class_name == NEW_CLASS_SENTINEL
    answer = pred.proposed_class if is_new else pred.class_name
    resolved = resolve(answer, confidence=pred.confidence)
    if resolved is None and is_new:
        row = opinion_row(
            outcome='new_class_pending',
            confidence_cat=pred.confidence,
            raw_label=answer,
            proposed_class=pred.proposed_class,
        )
        return row, {'crop_id': pred.img_id, 'proposed_class': pred.proposed_class}
    if resolved is None:
        row = opinion_row(
            outcome='unmatched',
            confidence_cat=pred.confidence,
            raw_label=answer,
            raw_class=pred.class_name,
        )
        return row, None
    row = opinion_row(
        outcome='matched',
        class_name=resolved,
        class_id_hint=name_to_id[resolved],
        confidence_cat=pred.confidence,
        raw_label=answer,
        raw_class=pred.proposed_class if is_new else None,
    )
    return row, None


def combined_opinion(
    reply: VlmCombinedReply, class_names: Sequence[str] | None, name_to_id: Mapping[str, int]
) -> dict[str, Any] | None:
    """The opinion of the region worker's combined reply (``via='combined'``).

    ``None`` when the call did not ask the class (``class_names`` empty or ``None``). The reply's
    ``class_id`` is an index into ``class_names``, not a registry class id: the registry id comes
    from ``name_to_id`` by name, and a name it lacks (renamed while the call ran) carries none.
    """
    names = class_names or []
    if not names:
        return None
    confidence = reply.class_confidence or 'low'
    index = reply.class_id
    if index is not None and 0 <= index < len(names):
        name = names[index]
        return opinion_row(
            outcome='matched',
            class_name=name,
            class_id_hint=name_to_id.get(name),
            confidence_cat=confidence,
            raw_label=name,
            via=COMBINED_VIA,
        )
    if reply.class_raw:
        return opinion_row(
            outcome='unmatched',
            confidence_cat=confidence,
            raw_label=reply.class_raw,
            raw_class=reply.class_raw,
            via=COMBINED_VIA,
        )
    reason = empty_answer_reason_for_index(index, len(names))
    return opinion_row(outcome='empty', empty_reason=reason.value, via=COMBINED_VIA)


# What a served class answer sets on the item document; none of it lands on an open-vocabulary target
# (the class the user's target named), whose class the fold keeps.
_CLASS_STATE_FIELDS = frozenset(
    {
        'class_id',
        'class_name',
        'class_source',
        'class_detector',
        'class_detector_version',
        'class_labeler',
        'class_labeled_at',
        'label_source',
        'needs_new_class',
        'vlm_raw_class',
        'vlm_proposed_class',
    }
)


def preview_class_fields(
    row: Mapping[str, Any],
    *,
    model: str,
    now: str,
    current: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The item-document fields a test-on-crop preview lays over the stored item for ``row``.

    A preview shows what the answer would serve: the class source is the one the fold serves for
    the opinion's outcome. An empty answer changes no class field, it only records the attempt.
    With ``current`` (the stored item) an unmatched answer also clears the machine class it
    contradicts, and an open-vocabulary target keeps its class and shows the answer as the
    suggestion (the fold's rule). Nothing is written; the real write is the opinion row.
    """
    outcome = row['outcome']
    if outcome == 'empty':
        return class_attempt_fields(now, EmptyClassReason(row['empty_reason']))
    fields: dict[str, Any] = {
        'label_source': 'vlm',
        'class_source': _VLM_WIRE_SOURCE[outcome],
        'vlm_confidence': row['confidence_cat'],
        'vlm_raw_label': row['raw_label'],
        **class_attempt_fields(now),
    }
    if row['raw_class']:
        fields['vlm_raw_class'] = row['raw_class']
    if outcome == 'matched':
        fields.update(
            class_id=row['class_id_hint'],
            class_name=row['class_name'],
            **class_provenance(model, '1', labeler=model, labeled_at=now),
        )
    elif outcome == 'new_class_pending':
        fields.update(vlm_proposed_class=row['proposed_class'], needs_new_class=True)
    if current is None:
        return fields
    if current.get('class_source') == OPEN_VOCAB_TARGET_CLASS_SOURCE:
        answer = row['class_name'] or row['proposed_class'] or row['raw_class']
        same = bool(answer) and normalize_class_name(str(answer)) == normalize_class_name(
            str(current.get('class_name') or '')
        )
        kept = {k: v for k, v in fields.items() if k not in _CLASS_STATE_FIELDS}
        return {**kept, 'vlm_proposed_class': None if same else answer}
    if outcome == 'unmatched':
        return {**unmatched_class_clear(dict(current)), **fields}
    return fields


def vlm_analyser_key(
    model: str, pack_stamp: str | None, endpoint: str
) -> tuple[AnalyserKey, dict[str, Any]]:
    """The analyser identity of a VLM class answer: the answering model, the prompt pack and the
    endpoint that served it (``name@revision``). The item wire reads the pack and the endpoint back
    from the analyser's configuration (``config_ref``), so they are part of what names it."""
    return ('vlm', model, VLM_ANALYSER_VERSION), {
        'prompt_pack': pack_stamp,
        'vlm_endpoint': endpoint,
    }


def _run_id(meta: RunMeta) -> uuid.UUID:
    parsed = parse_dashed(meta.run_id)
    if parsed is None:
        msg = f'assist run id {meta.run_id!r} is not a UUID (assist_answers.run_id is a uuid)'
        raise ValueError(msg)
    return parsed


def _run_created_at(meta: RunMeta) -> datetime:
    parsed = datetime.fromisoformat(meta.created_at)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def assist_answer_row(
    meta: RunMeta,
    *,
    class_name: str | None,
    class_confidence: str | None,
    attributes: Mapping[str, AttributeValue],
) -> dict[str, Any]:
    """The item-level ``assist_answers`` row of one run. It never names ``box_attributes``, so a
    write of it leaves the box answers of an earlier run alone.

    Raises:
        ValueError: ``meta.run_id`` is not a UUID, or ``meta.created_at`` is not a timestamp.
    """
    return {
        'run_id': _run_id(meta),
        'run_created_at': _run_created_at(meta),
        'class_name': class_name or None,
        'class_confidence': class_confidence if class_name else None,
        'attributes': [
            {'key': key, 'value': a.value, 'confidence': a.confidence}
            for key, a in attributes.items()
        ],
    }


def assist_analyser_key(meta: RunMeta) -> tuple[AnalyserKey, dict[str, Any]]:
    """The analyser of an assist run: the model, with the run fields that have no column."""
    return ('assist', meta.vlm_model, VLM_ANALYSER_VERSION), {
        'vlm_endpoint': meta.vlm_endpoint,
        'prompt_pack': meta.prompt_pack,
        'prompt_pack_revision': meta.prompt_pack_revision,
    }


__all__ = [
    'COMBINED_VIA',
    'AnalyserKey',
    'assist_analyser_key',
    'assist_answer_row',
    'combined_opinion',
    'opinion_row',
    'prediction_opinion',
    'preview_class_fields',
    'vlm_analyser_key',
]
