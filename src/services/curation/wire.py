"""The curation API's item wire format — one serializer for every endpoint.

Every endpoint that returns an item (``GET /crops``, ``GET /crops/{id}``,
``GET /review/{tab}``, ``GET /regions``, ``GET /regions/training_candidates``,
``GET /search/text``) and the ``crop.region_verified`` SSE event emit the
same keys for the same data, built here.

Wire names are FIXED. Region attributes always go out as the stock
``RegionFields()`` default names (``region_status``, ``region_bbox_norm``,
…) no matter what ``OP_REGION_FIELD_*`` storage override a deployment
sets: the storage instance only picks which OpenSearch key a value is
read from. With stock defaults the translation is the identity.

See ``docs/design/curation_api_contract.md``.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from typing import TYPE_CHECKING, Any, Final

from src.clients.occ_locks import is_locked_box, is_locked_item
from src.config.region_fields import RegionFields, get_region_fields
from src.domain.audit_math import AUDIT_FIELDS
from src.domain.item_labels import clarity_label, rank_label
from src.domain.item_text import ITEM_TEXT_LINES_FIELD, item_text_lines_to_wire
from src.domain.region_boxes import RegionBox, read_boxes, region_box_display_name
from src.services.curation.assist.item_wire import assist_to_wire
from src.services.curation.capture_wire import item_capture_to_wire
from src.services.curation.class_sources import (
    VLM_SUGGESTION_FIELDS,
    class_confidence,
    vlm_suggestion,
    vlm_suggestion_dismissed,
)
from src.services.curation.geometry_wire import geometry_wire


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.db.repos.item_records import ItemRecord


# Stock defaults double as the wire vocabulary. Never build this from env.
WIRE_REGION_FIELDS = RegionFields()

# `prefix` is not a document key; the embedding is a 1024-d vector no client
# needs; `*_legacy` columns are rollback-only storage.
#
# The per-item box-list summary fields and the list itself are excluded
# from the GENERIC per-attribute loop below (:func:`region_to_wire`)
# because they're served by :func:`region_boxes_to_wire` instead, with
# their own fixed wire keys (``region_boxes``, ``region_count``, …) --
# not the ``region_wire_key(attr)`` derivation this module uses for the
# legacy per-box scalars. ``boxes_state`` is never a top-level document
# key at all (it names the FIXED element key `state` inside one
# ``region_boxes`` list entry, used only to build nested queries via
# ``region_boxes.box_query``).
_NON_WIRE_REGION_ATTRS = frozenset(
    {
        'prefix',
        'status_before_requeue',
        'boxes',
        'boxes_state',
        'box_embeddings',
        'count',
        'rejected_count',
        'max_score',
        'set_complete',
        'revision',
        'box_seq',
    }
)

REGION_WIRE_ATTRS: tuple[str, ...] = tuple(
    f.name for f in dataclass_fields(RegionFields) if f.name not in _NON_WIRE_REGION_ATTRS
)


def region_wire_key(attr: str) -> str:
    """Wire JSON key for a ``RegionFields`` attribute (e.g. ``'status'`` ->
    ``'region_status'``), independent of any storage override."""
    return str(getattr(WIRE_REGION_FIELDS, attr))


REGION_WIRE_KEYS: tuple[str, ...] = tuple(region_wire_key(a) for a in REGION_WIRE_ATTRS)
_REGION_WIRE_PAIRS: tuple[tuple[str, str], ...] = tuple(
    zip(REGION_WIRE_ATTRS, REGION_WIRE_KEYS, strict=True)
)


def item_source_excludes(vector_excludes: Sequence[str]) -> list[str]:
    """``_source.excludes`` list for any item search/get that feeds
    :func:`serialize_item`: heavy vectors are never shipped to a client, so it is every vector
    field of the index (``vector_excludes``, ``vector_source_excludes()``)."""
    return list(vector_excludes)


def item_list_source_excludes(vector_excludes: Sequence[str]) -> list[str]:
    """``_source.excludes`` for a *list* endpoint (card grid / review queue
    / regions browse / semantic search) — :func:`item_source_excludes`
    plus ``class_id_history``.

    ``mask_polygon`` (up to 256 points) is only drawn on a single item's detail.
    ``class_id_history`` (up to 32 entries) is only ever read by the
    undo path (``label_undo.py``, which stays on
    :func:`item_source_excludes` — it needs the history) — no list
    renderer reads it. Shipping it in every row of a paginated list
    response decompresses + serializes a field nobody displays.
    """
    return [*item_source_excludes(vector_excludes), 'class_id_history', 'mask_polygon']


def item_context_source_excludes(vector_excludes: Sequence[str]) -> list[str]:
    """:func:`item_list_source_excludes` keeping ``mask_polygon``: the items of
    ``GET /images/{image_id}`` are drawn together over the source image, so
    each carries its outline (bounded by that route's item cap)."""
    return [e for e in item_list_source_excludes(vector_excludes) if e != 'mask_polygon']


def region_to_wire(src: dict[str, Any], storage: RegionFields | None = None) -> dict[str, Any]:
    """Read every wire region attribute from a stored doc, keyed by its
    fixed wire name."""
    f = storage or get_region_fields()
    return {key: src.get(getattr(f, attr)) for attr, key in _REGION_WIRE_PAIRS}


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


def cluster_object(src: dict[str, Any]) -> dict[str, Any] | None:
    """The served cluster of an item or box element, nested on the wire (plan 5.5); ``None``
    until a partition has been projected onto it."""
    if src.get('cluster_partition_id') is None:
        return None
    return {
        'uid': src.get('cluster_uid'),
        'partition_id': src.get('cluster_partition_id'),
        'state': src.get('cluster_state'),
        'score': src.get('cluster_score'),
        'margin': src.get('cluster_margin'),
        'assigned_by': src.get('cluster_assigned_by'),
        'display_no': None,
    }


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


def serialize_item(
    src: dict[str, Any],
    fallback_id: str = '',
    *,
    state_fields: Mapping[str, str],
    storage: RegionFields | None = None,
    api_prefix: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Project one stored items-index document onto the wire item.

    ``label`` is the region profile's slot label (:func:`slot_label`) when the caller serves many
    items and looked it up once; without it a box with no read text looks it up itself.

    ``state_fields`` maps each live item space's key to its state field
    (``item_state_fields()``); ``embedding_states`` reports the stored state of each. ``storage`` is the ``RegionFields`` instance the document was written
    with (default: the process-wide one); ``api_prefix`` defaults to the
    configured ``OP_API_PREFIX`` so server-built URLs match the mount.
    """
    f = storage or get_region_fields()
    prefix = _api_prefix() if api_prefix is None else api_prefix
    boxes = read_boxes(src, f)
    crop_id = src.get('crop_id') or fallback_id
    image_path = src.get('image_path', '')
    vlm_class_id, vlm_class_name = vlm_suggestion(src)
    label_conf, label_conf_source = class_confidence(src)
    probe_pred_class = src.get('probe_pred_class')
    probe_disagreement = src.get('probe_disagreement')
    probe_in_scope = None if probe_pred_class is None else probe_disagreement is not None
    proposed = _proposed_class(src, vlm_class_id, vlm_class_name)
    item: dict[str, Any] = {
        'id': crop_id,
        'crop_id': crop_id,
        'image_id': src.get('image_id', ''),
        'image_path': image_path,
        'source_image_path': image_path,
        'bbox_norm': src.get('bbox_norm') or [],
        'class_id': src.get('class_id'),
        'class_name': src.get('class_name', ''),
        'class_source': src.get('class_source', ''),
        # The detector/classifier score, whatever wrote the label.
        'confidence': float(src.get('confidence') or 0.0),
        # The confidence of the writer that set the label (VLM category
        # mapped to a number, or the classifier score); null for human /
        # merge / import labels.
        'class_confidence': label_conf,
        'class_confidence_source': label_conf_source,
        'label_source': src.get('label_source', ''),
        # Derived: either the class or the region was confirmed.
        'label_validated': bool(
            src.get('class_validated') or src.get(f.validated) or src.get('label_validated', False)
        ),
        'class_validated': bool(src.get('class_validated', False)),
        'class_detector': src.get('class_detector'),
        'class_detector_version': src.get('class_detector_version'),
        'class_labeled_at': src.get('class_labeled_at'),
        'class_labeler': src.get('class_labeler'),
        # Categorical VLM confidence (high/medium/low).
        'vlm_confidence': src.get('vlm_confidence'),
        # Provenance of the VLM's most recent write: prompt pack, and which
        # endpoint / model answered.
        'vlm_prompt_pack': src.get('vlm_prompt_pack'),
        'vlm_endpoint': src.get('vlm_endpoint'),
        'vlm_model': src.get('vlm_model'),
        # Last VLM class attempt, and why it gave no class (null = it did).
        'vlm_class_attempted_at': src.get('vlm_class_attempted_at'),
        'vlm_class_empty_reason': src.get('vlm_class_empty_reason'),
        # The VLM's class answer verbatim — for vlm_unmatched, the label it
        # named outside the registry (class_name is whatever the item
        # already carried).
        'vlm_raw_class': src.get('vlm_raw_class'),
        # The VLM's unvalidated class choice (registry id + name), or a
        # proposed new class (name only). Null otherwise.
        'vlm_proposed_class_id': vlm_class_id,
        'vlm_proposed_class_name': vlm_class_name,
        # The class a one-key confirm would apply: the VLM suggestion when
        # there is one, else the current class (or the raw unmatched VLM
        # answer as the name).
        **proposed,
        **display_name_of(src, proposed['proposed_class_name']),
        # Human flagged "needs a class the registry doesn't have yet".
        'needs_new_class': bool(src.get('needs_new_class', False)),
        'needs_new_class_note': src.get('needs_new_class_note'),
        # Per item space: whether the item has a vector in it, and why not. A space the item
        # has no state in (written before the field existed, or not built yet) is absent.
        'embedding_states': {
            space_key: state
            for space_key, field in state_fields.items()
            if (state := src.get(field))
        },
        'cluster': cluster_object(src),
        'class_excluded': bool(src.get('class_excluded', False)),
        'excluded_reason': src.get('excluded_reason'),
        'excluded_at': src.get('excluded_at'),
        # Set = hidden from every /review tab (discard / review_dismiss).
        'review_dismissed_at': src.get('review_dismissed_at'),
        'source': src.get('source') or '',
        'test_holdout': bool(src.get('test_holdout', False)),
        # Server-computed lock rule (src.clients.occ_locks.is_locked_item): a
        # human- or import-owned label, box or verdict that no automated
        # writer will touch. The client never re-derives it.
        'label_locked': is_locked_item(src, f, boxes),
        # Dataset-import provenance.
        'import_ids': list(src.get('import_ids') or []),
        'dataset_split': src.get('dataset_split'),
        'imported_at': src.get('imported_at'),
        'proposed_by_import': src.get('proposed_by_import'),
        'on_negative_frame': bool(src.get('on_negative_frame', False)),
        'import_standalone_region': bool(src.get('import_standalone_region', False)),
        'proposal_chain': list(src.get('proposal_chain') or []),
        # Project-combine provenance: where the copied item came from, and a
        # label conflict the combine left for a human (``combine_conflict``).
        'origin_project': src.get('origin_project'),
        'origin_item_id': src.get('origin_item_id'),
        'origin_image_id': src.get('origin_image_id'),
        'origin_split': src.get('origin_split'),
        'combine_conflict': bool(src.get('combine_conflict', False)),
        'combine_conflict_origins': list(src.get('combine_conflict_origins') or []),
        'combine_merged_origins': list(src.get('combine_merged_origins') or []),
        'crop_rank_in_image': src.get('crop_rank_in_image'),
        'crop_area_norm': src.get('crop_area_norm'),
        'blur_lap_ratio': src.get('blur_lap_ratio'),
        'clarity_label': clarity_label(src.get('blur_lap_ratio')),
        'rank_label': rank_label(src.get('crop_rank_in_image')),
        'proposal_name': src.get('proposal_name'),
        'detector_class_name': src.get('detector_class_name'),
        'detector_class_id': src.get('detector_class_id'),
        'detector_confidence': src.get('detector_confidence'),
        # Full-image open-vocabulary pass: the prompt that found the item, the
        # set@revision that ran it, and the outline (source frame, normalized).
        # List endpoints send ``mask_polygon`` as null (``item_list_source_excludes``);
        # ``GET /crops/{id}`` and ``GET /images/{image_id}`` carry it.
        'source_prompt': src.get('source_prompt'),
        'open_vocab_set': src.get('open_vocab_set'),
        'open_vocab_revision': src.get('open_vocab_revision'),
        'mask_polygon': src.get('mask_polygon'),
        'probe_pred_class': probe_pred_class,
        'probe_pred_class_id': src.get('probe_pred_class_id'),
        'probe_pred_entropy': src.get('probe_pred_entropy'),
        # D1: null means the probe has no opinion (either it hasn't scored
        # this item, or — when this item's current class isn't one the probe
        # was trained on — it structurally can't disagree with a class it
        # was never shown). The UI must treat null as "no opinion" and never
        # offer an "accept model's class" action for it; only a real
        # True/False value is an actual probe opinion. See
        # src.services.curation.probe_predictions for how this is computed.
        'probe_disagreement': probe_disagreement,
        # Explicit, so a client never has to infer scope from
        # probe_disagreement being null: None when the probe hasn't scored
        # this item at all; once scored, True iff the item's class was one
        # the probe was trained on (probe_disagreement is then a real
        # True/False), False when the probe scored the item but the item's
        # class is outside the probe's class set (probe_disagreement is
        # then null — structurally no opinion, not an agreement).
        'probe_in_scope': probe_in_scope,
        # The probe checkpoint's version tag (see probe_predictions.py's
        # probe_model_version) -- the closest thing this system has to a
        # "probe run id" today; null before the probe has ever scored this
        # item.
        'probe_model_version': src.get('probe_model_version'),
        # D1 follow-up: the backend's own accept/no-accept decision, so the
        # frontend never re-derives a threshold. Null mirrors
        # probe_in_scope/probe_disagreement (probe hasn't scored this item);
        # true only when in-scope + disagreeing + confident enough (see
        # CurationConfig.probe_actionable_min_confidence); false for every
        # other case, including disagreeing-but-unsure.
        'probe_actionable': probe_actionable(
            probe_pred_class=probe_pred_class,
            probe_in_scope=probe_in_scope,
            probe_disagreement=probe_disagreement,
            probe_pred_confidence=src.get('probe_pred_confidence'),
        ),
        'mistakenness_score': src.get('mistakenness_score'),
        'mistakenness_method': src.get('mistakenness_method'),
        'mistakenness_version': src.get('mistakenness_version'),
        'mistakenness_scored_at': src.get('mistakenness_scored_at'),
        'uniqueness_score': src.get('uniqueness_score'),
        'near_dup_group_id': src.get('near_dup_group_id'),
        'near_dup_group_size': src.get('near_dup_group_size'),
        'near_dup_is_representative': src.get('near_dup_is_representative'),
        'updated_at': src.get('updated_at') or '',
        **geometry_wire(src),
        'thumbnail_url': f'{prefix}/crops/{crop_id}/thumbnail?v={int(src.get("geometry_revision") or 0)}',
        # Every OCR line on the item crop; [] when none / not yet read.
        'item_text_lines': item_text_lines_to_wire(src.get(ITEM_TEXT_LINES_FIELD)),
    }
    # The accuracy audit's state (drawn or not, the machine label it carried, the verdict).
    item.update({key: src.get(key) for key in AUDIT_FIELDS})
    item.update(region_to_wire(src, f))
    item.update(
        region_boxes_to_wire(src, f, crop_id=crop_id, prefix=prefix, label=label, boxes=boxes)
    )
    # The VLM's suggestions (class answer, pack attributes), apart from the labels.
    item['capture'] = item_capture_to_wire(src)
    item['assist'] = assist_to_wire(src.get('assist'), {b['box_id'] for b in item['region_boxes']})
    return item


def serialize_items(
    rows: Sequence[tuple[str, dict[str, Any]]], *, state_fields: Mapping[str, str]
) -> list[dict[str, Any]]:
    """:func:`serialize_item` over ``(fallback id, document)`` rows with the project base and the
    region slot label looked up once for the page, not once per row."""
    prefix, label = _api_prefix(), slot_label()
    return [
        serialize_item(src, fid, state_fields=state_fields, api_prefix=prefix, label=label)
        for fid, src in rows
    ]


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
    storage: RegionFields | None = None,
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
    f = storage or get_region_fields()
    stored = read_boxes(src, f) if boxes is None else boxes
    # A profile lookup only for an item with an unread box, and not at all when the caller passed it.
    if label is None and any(not b.text for b in stored):
        label = slot_label()
    wired = [
        region_box_to_wire(src, box, crop_id=crop_id, prefix=prefix, ordinal=n, label=label)
        for n, box in enumerate(stored, start=1)
    ]
    return {
        'region_boxes': wired,
        'region_count': int(src.get(f.count) or 0),
        'region_rejected_count': int(src.get(f.rejected_count) or 0),
        'region_max_score': src.get(f.max_score),
        'region_set_complete': src.get(f.set_complete),
        'region_revision': int(src.get(f.revision) or 0),
    }


# The document serializer still emits the two server-path keys until lane S9a deletes it; the
# contract (``ItemDoc``) and the record serializer serve none (owner ruling F7).
SERVER_PATH_KEYS: frozenset[str] = frozenset({'image_path', 'source_image_path'})
ITEM_WIRE_KEYS: frozenset[str] = (
    frozenset(serialize_item({}, 'x', state_fields={}, api_prefix='')) - SERVER_PATH_KEYS
)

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
    'ITEM_WIRE_KEYS',
    'REGION_ROW_EXTRA_KEYS',
    'REGION_WIRE_ATTRS',
    'REGION_WIRE_KEYS',
    'REVIEW_EXTRA_KEYS',
    'SEARCH_EXTRA_KEYS',
    'SERVER_PATH_KEYS',
    'TRAINING_CANDIDATE_EXTRA_KEYS',
    'WIRE_REGION_FIELDS',
    'box_thumbnail_url',
    'display_name_of',
    'item_context_source_excludes',
    'item_display_name',
    'item_list_source_excludes',
    'item_source_excludes',
    'region_box_name',
    'region_box_to_wire',
    'region_boxes_to_wire',
    'region_event_payload',
    'region_to_wire',
    'region_wire_key',
    'serialize_item',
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
