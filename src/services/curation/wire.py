"""The curation API's item wire format — one serializer for every endpoint.

Every endpoint that returns an item (``GET /crops``, ``GET /crops/{id}``,
``GET /review/{tab}``, ``GET /regions``, ``GET /regions/training_candidates``,
``GET /search/text``) and the ``crop.region_verified`` SSE event emit the
same keys for the same data, built here.

Wire names are FIXED: the region attributes go out as ``region_status``, ``region_reason``, …
(:data:`REGION_WIRE_KEYS`).

See ``docs/design/curation_api_contract.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from src.domain.region_boxes import RegionBox, is_locked_box, read_boxes, region_box_display_name
from src.services.curation.class_sources import (
    VLM_SUGGESTION_FIELDS,
    vlm_suggestion,
    vlm_suggestion_dismissed,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.repos.item_records import ItemRecord


# The region keys every item wire carries, written out once. The record serializer
# (`wire_record`) fills exactly these, and the contract and the TypeScript types list the same.
REGION_WIRE_KEYS: tuple[str, ...] = (
    'region_status',
    'region_reason',
    'region_rejection_reason',
    'region_validated',
    'region_auto_confirmed',
    'region_verified',
    'region_verified_at',
    'region_verifier',
    'region_verifier_version',
    'region_visible',
    'region_detector_chain',
    'region_detected_at',
    'region_profile',
    'region_profile_revision',
    'region_class_id',
    'region_label_source',
    'region_pairing',
    'region_skip_verify',
    'region_gate_skip',
)
REGION_STATUS_WIRE_KEY = 'region_status'


def parse_xyxy(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list | tuple) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _source_to_parent(src: dict[str, Any], region: tuple[float, float, float, float]) -> Any:
    parent = parse_xyxy(src.get('bbox_norm'))
    if parent is None:
        return None
    px1, py1, px2, py2 = parent
    pw, ph = px2 - px1, py2 - py1
    rx1, ry1, rx2, ry2 = region
    return [
        min(max((rx1 - px1) / pw, 0.0), 1.0),
        min(max((ry1 - py1) / ph, 0.0), 1.0),
        min(max((rx2 - px1) / pw, 0.0), 1.0),
        min(max((ry2 - py1) / ph, 0.0), 1.0),
    ]


DEFAULT_SLOT_LABEL = 'Region'


def _proposed_class(
    src: dict[str, Any], vlm_class_id: int | None, vlm_class_name: str | None
) -> dict[str, Any]:
    if vlm_class_name is not None:
        return {'proposed_class_id': vlm_class_id, 'proposed_class_name': vlm_class_name}
    if vlm_suggestion_dismissed(src):
        # The current class *is* the rejected VLM pick; confirming must not apply it.
        return {'proposed_class_id': None, 'proposed_class_name': ''}
    return {
        'proposed_class_id': src.get('class_id'),
        'proposed_class_name': src.get('vlm_raw_class') or src.get('class_name') or '',
    }


DISPLAY_NAME_FIELDS: Final = (
    *VLM_SUGGESTION_FIELDS,
    'vlm_raw_class',
    'proposal_name',
    'detector_class_name',
)
"""The stored fields :func:`item_display_name` reads: a query that fetches items only to name
them (a card's boxes) asks for these."""


def display_name_of(src: dict[str, Any], proposed_name: str) -> dict[str, str]:
    """The one name a page shows for the item and where it came from, so no page picks its own.

    The class name when the item has a class, else the proposed class, else the detector's own
    label (an item the detector found but nobody has classed yet). ``none`` when nothing names it.
    """
    if src.get('class_name'):
        return {'display_name': src['class_name'], 'display_name_kind': 'class'}
    if proposed_name:
        return {'display_name': proposed_name, 'display_name_kind': 'proposed'}
    detector = src.get('proposal_name') or src.get('detector_class_name')
    if detector:
        return {'display_name': detector, 'display_name_kind': 'detector'}
    return {'display_name': '', 'display_name_kind': 'none'}


def item_display_name(src: dict[str, Any]) -> dict[str, str]:
    """``display_name_of`` for a stored item, deriving the proposed class the wire would serve."""
    vlm_class_id, vlm_class_name = vlm_suggestion(src)
    proposed = _proposed_class(src, vlm_class_id, vlm_class_name)
    return display_name_of(src, proposed['proposed_class_name'])


def slot_label() -> str:
    """The slot label of the active region profile (``Region`` when it names none)."""
    from src.services.detection.profile_registry import get_active_region_profile

    profile = get_active_region_profile()
    return (profile.display_name_singular if profile else '') or DEFAULT_SLOT_LABEL


def region_box_name(box: RegionBox, ordinal: int, label: str | None = None) -> str:
    """``region_box_display_name`` with the active profile's slot label, looked up only for a box
    that has no read text; a caller naming many boxes passes the ``label`` it looked up once."""
    if box.text:
        return box.text
    return region_box_display_name(
        box, slot_label=slot_label() if label is None else label, ordinal=ordinal
    )


def _api_prefix() -> str:
    """The bound project's base (``{api_prefix}/projects/{slug}``): every
    served URL is scoped to the project that served it."""
    from src.config.project_context import project_api_base

    return project_api_base()


def _probe_actionable_min_confidence() -> float:
    from src.config import get_curation_config

    return get_curation_config().probe_actionable_min_confidence


def probe_actionable(
    *,
    probe_pred_class: Any,
    probe_in_scope: bool | None,
    probe_disagreement: bool | None,
    probe_pred_confidence: float | None,
    min_confidence: float | None = None,
) -> bool | None:
    """Whether a client should offer "accept model's class" for this item.

    ``None`` when the probe hasn't scored the item at all (mirrors
    ``probe_in_scope``/``probe_disagreement``'s own null). Once scored,
    ``True`` only when all three hold: the item's class is one the probe
    was trained on (``probe_in_scope``), the probe's top-1 differs from it
    (``probe_disagreement``), and the probe is confident enough in its
    own top-1 (``probe_pred_confidence >= min_confidence``) -- a
    disagreeing-but-unsure probe (e.g. near-uniform posterior) must not
    be offered as a one-click accept. ``False`` for every other case:
    in-scope + agreeing, out-of-scope, or disagreeing-but-unsure.

    Confidence, not entropy, gates this -- see
    ``CurationConfig.probe_actionable_min_confidence``'s docstring for why
    ``probe_pred_entropy`` isn't a reliable normalized signal here.
    """
    if probe_pred_class is None:
        return None
    threshold = _probe_actionable_min_confidence() if min_confidence is None else min_confidence
    return bool(
        probe_in_scope
        and probe_disagreement is True
        and probe_pred_confidence is not None
        and probe_pred_confidence >= threshold
    )


def box_thumbnail_url(prefix: str, crop_id: str, box_id: str) -> str:
    """The region close-up of one box (``GET /crops/{id}/region_thumbnail``
    needs its ``box_id``): the one place that URL is built."""
    return f'{prefix}/crops/{crop_id}/region_thumbnail?box_id={box_id}'


# Match keys the index searches; the readable ``text`` is what a client sees.
STORAGE_ONLY_BOX_KEYS: tuple[str, ...] = ('text_norm', 'text_fold')


def region_box_to_wire(
    src: dict[str, Any],
    box: RegionBox,
    *,
    crop_id: str = '',
    prefix: str = '',
    ordinal: int = 1,
    label: str | None = None,
) -> dict[str, Any]:
    """One ``RegionBoxWire`` element: the stored box plus the server-derived
    ``locked``, ``bbox_in_parent`` (item-crop frame, relative to ``src``'s
    item box) and ``thumbnail_url`` (``None`` without a ``crop_id``). The
    one place the box wire is built: a stored box and a test-run candidate
    render with the same keys."""
    doc = box.to_doc()
    for key in STORAGE_ONLY_BOX_KEYS:
        del doc[key]
    doc['locked'] = is_locked_box(box)
    doc['display_name'] = region_box_name(box, ordinal, label)
    doc['bbox_in_parent'] = _source_to_parent(src, box.bbox_norm)
    doc['thumbnail_url'] = box_thumbnail_url(prefix, crop_id, box.box_id) if crop_id else None
    return doc


def region_boxes_to_wire(
    src: dict[str, Any],
    *,
    crop_id: str = '',
    prefix: str = '',
    label: str | None = None,
    boxes: Sequence[RegionBox] | None = None,
) -> dict[str, Any]:
    """The per-item box list plus its item-level summary fields.
    Each ``RegionBoxWire`` element also carries
    ``bbox_in_parent`` (the item-crop frame, derived; ``None`` with no
    usable item box) and ``thumbnail_url`` (``crop_id`` unset -> both
    keys omitted, e.g. a bare doc with no crop identity)."""
    stored = read_boxes(src) if boxes is None else boxes
    # A profile lookup only for an item with an unread box, and not at all when the caller passed it.
    if label is None and any(not b.text for b in stored):
        label = slot_label()
    wired = [
        region_box_to_wire(src, box, crop_id=crop_id, prefix=prefix, ordinal=n, label=label)
        for n, box in enumerate(stored, start=1)
    ]
    return {
        'region_boxes': wired,
        'region_count': int(src.get('region_count') or 0),
        'region_rejected_count': int(src.get('region_rejected_count') or 0),
        'region_max_score': src.get('region_max_score'),
        'region_set_complete': src.get('region_set_complete'),
        'region_revision': int(src.get('region_revision') or 0),
    }


# Endpoint-specific keys layered on top of the shared item. Everything
# else is identical across endpoints.
REVIEW_EXTRA_KEYS = frozenset({'reason'})
# A region row is the item plus the box it is about (``None`` for an item row)
# and ``row_key``, its always-present list-unique key.
REGION_ROW_EXTRA_KEYS = frozenset({'region_box_id', 'row_key'})
TRAINING_CANDIDATE_EXTRA_KEYS = REGION_ROW_EXTRA_KEYS | {'selection_reason'}
SEARCH_EXTRA_KEYS = frozenset({'semantic_score', 'score_space'})


def region_event_payload(
    crop_id: str, *, region_status: str | None, region_count: int | None = None
) -> dict[str, Any]:
    """``crop.region_verified`` SSE payload. Keys are wire names, same as
    the item's: the item status and how many accepted boxes it now holds."""
    return {
        'type': 'crop.region_verified',
        'topic': 'region_status',
        'crop_id': crop_id,
        'region_status': region_status,
        'region_count': region_count,
    }


__all__ = [
    'DEFAULT_SLOT_LABEL',
    'DISPLAY_NAME_FIELDS',
    'REGION_ROW_EXTRA_KEYS',
    'REGION_STATUS_WIRE_KEY',
    'REGION_WIRE_KEYS',
    'REVIEW_EXTRA_KEYS',
    'SEARCH_EXTRA_KEYS',
    'TRAINING_CANDIDATE_EXTRA_KEYS',
    'box_thumbnail_url',
    'display_name_of',
    'item_display_name',
    'region_box_name',
    'region_box_to_wire',
    'region_boxes_to_wire',
    'region_event_payload',
    'serialize_record',
    'serialize_records',
]


def serialize_record(
    record: ItemRecord, *, api_prefix: str | None = None, label: str | None = None
) -> dict[str, Any]:
    """The wire item of a typed record (:func:`src.services.curation.wire_record.serialize_record`).

    The record serializer lives in its own module, which needs the helpers above; it is imported
    when first called."""
    from src.services.curation.wire_record import serialize_record as serialize

    return serialize(record, api_prefix=api_prefix, label=label)


def serialize_records(records: Sequence[ItemRecord]) -> list[dict[str, Any]]:
    """:func:`serialize_record` over a page, with the project base and the region slot label looked
    up once for the page."""
    from src.services.curation.wire_record import serialize_records as serialize

    return serialize(records)
