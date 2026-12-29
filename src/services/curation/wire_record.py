"""The wire item of a typed item record (15b P2): the same keys as :func:`serialize_item`, read
from an :class:`~src.db.repos.item_records.ItemRecord` instead of a search document.

Kept apart from :mod:`src.services.curation.wire`, which holds the document serializer until lane
S9a deletes it; ``wire`` re-exports :func:`serialize_record` and :func:`serialize_records`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.domain import fold_locks as locks
from src.domain.ingest_class_sources import (
    OPEN_VOCAB_TARGET_CLASS_SOURCE,
    is_classifier_class_source,
)
from src.domain.item_geometry import NOT_AN_OBJECT, crop_revision
from src.domain.item_labels import clarity_label, exposure_label, rank_label
from src.domain.item_text import item_text_lines_to_wire
from src.domain.region_boxes import RegionBox, box4, item_rejection_reason
from src.domain.wire_ids import to_wire
from src.schemas.curation.project_features import DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE
from src.services.curation.assist.item_wire import assist_to_wire
from src.services.curation.capture_wire import capture_to_wire
from src.services.curation.class_sources import (
    VLM_CATEGORY_SCORE,
    VLM_CLASS_SOURCES,
    VLM_NEW_CLASS_PENDING_CLASS_SOURCE,
    VLM_SUGGESTION_CLASS_SOURCES,
)
from src.services.curation.geometry_wire import (
    LABEL_DELETED,
    LABEL_HOLDOUT,
    LABEL_HUMAN,
    LABEL_IMPORT,
)
from src.services.curation.image_facts import crop_preview_url, crop_thumbnail_url
from src.services.curation.plate_text_mode import active_profile_marks_plate_text, text_admitted
from src.services.curation.wire import (
    REGION_WIRE_KEYS,
    _api_prefix,
    display_name_of,
    probe_actionable,
    region_box_to_wire,
    slot_label,
)
from src.services.curation.wire_provenance import (
    assist_provenance,
    audit_provenance,
    class_labeled_at,
    class_provenance,
    cluster_ref,
    import_provenance,
    open_vocab_provenance,
    proposal_chain,
    region_profile_provenance,
    score_provenance,
    vlm_provenance,
)
from src.services.detection.region_text import TEXT_BOX_ATTRS


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.db.repos.item_records import BoxRecord, DetectionRecord, ItemRecord


def _iso(value: Any) -> str | None:
    return None if value is None else str(value.isoformat())


def _vlm_suggestion_of(record: ItemRecord) -> tuple[int | None, str | None]:
    """``(class_id, class_name)`` the VLM suggests: its choice while the label is unvalidated, a
    proposed new class by name only, nothing once a person dismissed it."""
    state = record.state
    if state.vlm_suggestion_dismissed or state.class_validated:
        return None, None
    if state.class_source in (VLM_NEW_CLASS_PENDING_CLASS_SOURCE, OPEN_VOCAB_TARGET_CLASS_SOURCE):
        vlm = next((o for o in record.opinions if o.source == 'vlm'), None)
        return None, (vlm.proposed_class if vlm else None) or None
    if state.class_source in VLM_SUGGESTION_CLASS_SOURCES and state.class_id is not None:
        return state.class_id, record.class_name or None
    return None, None


def _record_class_confidence(record: ItemRecord) -> tuple[float | None, str | None]:
    """The confidence of the writer that set the label: the VLM category as a number, or a
    classifier's score; nothing for a person, a merge or an import."""
    state = record.state
    if state.class_source in VLM_CLASS_SOURCES:
        score = VLM_CATEGORY_SCORE.get(state.vlm_confidence or '')
        return (score, 'vlm') if score is not None else (None, None)
    if is_classifier_class_source(state.class_source) and state.class_confidence is not None:
        return float(state.class_confidence), 'model'
    return None, None


def _detector_detection(record: ItemRecord) -> DetectionRecord | None:
    """The detection that gives the object's box: the one of ``detector_analyser_id``, else the
    first detection."""
    chosen = record.state.detector_analyser_id
    for d in record.detections:
        if d.analyser_id == chosen:
            return d
    return record.detections[0] if record.detections else None


def _record_locks(record: ItemRecord) -> tuple[bool, bool]:
    """``(label_locked, editor_locked)`` on the folded state (:mod:`src.domain.fold_locks`)."""
    s = record.state
    deleted = s.excluded and s.excluded_reason == NOT_AN_OBJECT
    import_geometry = locks.has_import_geometry(
        import_ids=[str(i) for i in s.import_ids or ()],
        class_source=s.class_source,
        class_validated=s.class_validated,
    )
    locked = locks.is_locked_item(
        class_locked=locks.is_locked_class(
            class_source=s.class_source, class_validated=s.class_validated, holdout=s.holdout
        ),
        geometry_locked=locks.is_locked_geometry(
            human_geometry=s.geometry_source == 'human' or deleted,
            import_geometry=import_geometry,
            holdout=s.holdout,
        ),
        any_box_locked=any(
            locks.box_is_locked(
                source=b.source,
                rejection_reason=b.rejection_reason,
                text_source=b.text_source,
                state=b.state,
            )
            for b in record.boxes
        ),
        region_validated=s.region_validated,
        region_verifier=s.region_verifier,
    )
    editor = locks.is_editor_locked(
        import_geometry=import_geometry, holdout=s.holdout, deleted=deleted
    )
    return locked, editor


def _lock_label(record: ItemRecord, *, import_geometry: bool) -> str | None:
    s = record.state
    if s.excluded and s.excluded_reason == NOT_AN_OBJECT:
        return LABEL_DELETED
    if s.geometry_source == 'human':
        return LABEL_HUMAN
    if import_geometry:
        return LABEL_IMPORT
    return LABEL_HOLDOUT if s.holdout else None


def text_shown(record: ItemRecord) -> bool:
    """Whether the record's boxes may serve their readings: always, unless the active profile marks
    its regions as plate text and the project's effective mode is ``off``."""
    return text_admitted(record.text_mode, marked=active_profile_marks_plate_text())


def record_box(box: BoxRecord, *, text_shown: bool) -> RegionBox:
    """The ``RegionBox`` of a stored box: the folded state with its readings. With ``text_shown``
    false (the mode of plate text is ``off``) it carries no reading field at all."""
    served = _record_box(box)
    if text_shown:
        return served
    blank: dict[str, Any] = dict.fromkeys(TEXT_BOX_ATTRS)
    return replace(served, **blank)


def _record_box(box: BoxRecord) -> RegionBox:
    readings = {t.reader: t for t in box.texts}
    primary = readings.get(box.text_source or '') or next(iter(readings.values()), None)
    return RegionBox(
        box_id=box.box_id,
        bbox_norm=box4(box.bbox),
        state=box.state,
        score=box.score,
        detector=box.detector,
        detector_version=box.detector_version,
        source=box.source,
        bbox_correct=box.bbox_correct,
        confidence=box.confidence,
        rejection_reason=box.rejection_reason,
        text=box.text,
        text_raw=primary.text_raw if primary else None,
        text_source=box.text_source,
        text_frame=box.text_frame,
        text_fold=box.text_fold,
        text_confidence=primary.confidence if primary else None,
        text_conf_char_min=box.text_conf_char_min,
        text_reader=box.text_reader,
        text_reader_version=box.text_reader_version,
        text_tier=box.text_tier,
        text_frames=box.text_frames,
        text_frames_agree=box.text_frames_agree,
        text_vote_id=None if box.text_vote_id is None else to_wire(box.text_vote_id),
        text_vlm=readings['vlm'].text if 'vlm' in readings else None,
        text_ocr=readings['ocr'].text if 'ocr' in readings else None,
        text_choice=box.text_choice,
        text_vlm_invalid=readings['vlm'].invalid if 'vlm' in readings else None,
        text_disagreement=box.text_disagreement,
        detected_at=_iso(box.detected_at),
    )


def _record_region(record: ItemRecord, boxes: Sequence[RegionBox]) -> dict[str, Any]:
    s, r = record.state, record.region_result
    values: dict[str, Any] = {
        'region_status': s.region_status,
        'region_reason': r.reason if r else None,
        'region_rejection_reason': item_rejection_reason(boxes),
        'region_validated': s.region_validated,
        'region_auto_confirmed': r.auto_confirmed if r else None,
        'region_verified': r.verified if r else None,
        'region_verified_at': _iso(r.verified_at) if r else None,
        'region_verifier': s.region_verifier,
        'region_verifier_version': r.verifier_version if r else None,
        'region_visible': r.visible if r else None,
        'region_detector_chain': list(r.detector_chain) if r else None,
        'region_detected_at': _iso(r.detected_at) if r else None,
        'region_label_source': s.region_label_source,
        'region_skip_verify': r.skip_verify if r else None,
        'region_gate_skip': r.gate_skip if r else None,
    }
    values.update(region_profile_provenance(record))
    return {key: values.get(key) for key in REGION_WIRE_KEYS}


def _record_origin(record: ItemRecord) -> dict[str, Any]:
    """The origin of a combined item and the conflicts and merges it holds. The origin item id is
    the item's own id: a combine copies an item under its source crop id."""
    o = record.origin
    named = o is not None and o.project is not None
    return {
        'origin_project': o.project if o else None,
        'origin_item_id': to_wire(record.crop_id) if named else None,
        'origin_image_id': None if o is None or o.image_id is None else to_wire(o.image_id),
        'origin_split': o.split if o else None,
        'origin_t_s': o.t_s if o else None,
        'combine_conflict_origins': list(o.conflict_origins) if o else [],
        'combine_merged_origins': list(o.merged_origins) if o else [],
    }


def _record_probe(record: ItemRecord, probe_floor: float) -> dict[str, Any]:
    probe = record.probe
    if probe is None:
        return {
            'probe_pred_class': None,
            'probe_pred_class_id': None,
            'probe_pred_entropy': None,
            'probe_disagreement': None,
            'probe_in_scope': None,
            'probe_actionable': None,
        }
    disagreement = None
    if probe.class_name is not None and record.class_name:
        disagreement = probe.disagrees
    in_scope = disagreement is not None
    return {
        'probe_pred_class': probe.class_name,
        'probe_pred_class_id': probe.class_id_hint,
        'probe_pred_entropy': probe.entropy,
        'probe_disagreement': disagreement,
        'probe_in_scope': in_scope,
        'probe_actionable': probe_actionable(
            probe_pred_class=probe.class_name,
            probe_in_scope=in_scope,
            probe_disagreement=disagreement,
            probe_pred_confidence=probe.confidence,
            min_confidence=probe_floor,
        ),
    }


def _record_scores(record: ItemRecord) -> dict[str, Any]:
    by_kind = {sc.kind: sc for sc in record.scores}
    mistaken, unique = by_kind.get('mistakenness'), by_kind.get('uniqueness')
    return {
        'mistakenness_score': mistaken.score if mistaken else None,
        'mistakenness_scored_at': _iso(mistaken.scored_at) if mistaken else None,
        'uniqueness_score': unique.score if unique else None,
    }


def _record_assist(record: ItemRecord, box_ids: set[str]) -> dict[str, Any] | None:
    a = record.assist
    if a is None:
        return None
    return assist_to_wire(
        {
            'run_id': to_wire(a.run_id),
            'run_created_at': _iso(a.run_created_at),
            'class_name': a.class_name,
            'class_confidence': a.class_confidence,
            'attributes': a.attributes,
            'boxes': a.box_attributes,
            **assist_provenance(record),
        },
        box_ids,
    )


def _record_capture(record: ItemRecord) -> dict[str, Any] | None:
    c = record.capture
    if c is None or (c.taken_local is None and c.taken_utc is None):
        return None
    return capture_to_wire({'taken_local': _iso(c.taken_local), 'taken_utc': _iso(c.taken_utc)})


def _record_lines(record: ItemRecord) -> list[dict[str, Any]]:
    return item_text_lines_to_wire(
        [
            {
                'text': ln.text,
                'box_norm': ln.box_norm,
                'confidence': ln.rec_score,
                'rel_height': ln.rel_height,
            }
            for ln in record.text_lines
        ]
    )


def _outline(polygon: list[float] | None) -> list[list[float]] | None:
    if not polygon:
        return None
    return [[polygon[i], polygon[i + 1]] for i in range(0, len(polygon) - 1, 2)]


def _triples(flat: list[float] | None) -> list[list[float]] | None:
    """Key points as the wire serves them: one ``[x, y, visibility]`` per point."""
    if not flat:
        return None
    return [flat[i : i + 3] for i in range(0, len(flat) - 2, 3)]


def _classifier_suggestion(record: ItemRecord) -> dict[str, Any]:
    """The classifier's own name and confidence for the item, project class or not."""
    found = next((o for o in record.opinions if o.source == 'classifier'), None)
    return {
        'classifier_class_name': found.raw_class if found else None,
        'classifier_confidence': found.confidence if found else None,
    }


def serialize_record(
    record: ItemRecord,
    *,
    probe_floor: float = DEFAULT_PROBE_ACTIONABLE_MIN_CONFIDENCE,
    api_prefix: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Project one typed item record onto the wire item. It serves the photo by ``image_id`` and
    the served URLs and carries no server path.

    ``label`` is the region profile's slot label (:func:`slot_label`) when the caller serves many
    items and looked it up once; ``api_prefix`` defaults to the bound project's base. ``probe_floor`` is the
    project's confidence floor for ``probe_actionable``."""
    prefix = _api_prefix() if api_prefix is None else api_prefix
    s = record.state
    group = record.near_dup
    crop_id = to_wire(record.crop_id)
    vlm = next((o for o in record.opinions if o.source == 'vlm'), None)
    vlm_class_id, vlm_class_name = _vlm_suggestion_of(record)
    label_conf, label_conf_source = _record_class_confidence(record)
    detection = _detector_detection(record)
    named = {
        'class_name': record.class_name,
        'proposal_name': detection.proposal_name if detection else None,
        'detector_class_name': s.detector_class_name,
    }
    raw_class = vlm.raw_class if vlm else None
    if vlm_class_name is not None:
        proposed = {'proposed_class_id': vlm_class_id, 'proposed_class_name': vlm_class_name}
    elif s.vlm_suggestion_dismissed:
        proposed = {'proposed_class_id': None, 'proposed_class_name': ''}
    else:
        proposed = {
            'proposed_class_id': s.class_id,
            'proposed_class_name': raw_class or record.class_name or '',
        }
    boxes = [record_box(b, text_shown=text_shown(record)) for b in record.boxes]
    label_locked, editor_locked = _record_locks(record)
    import_geometry = locks.has_import_geometry(
        import_ids=[str(i) for i in s.import_ids or ()],
        class_source=s.class_source,
        class_validated=s.class_validated,
    )
    open_vocab = next((d for d in record.detections if d.prompt is not None), None)
    pose = next((d for d in record.detections if d.keypoints is not None), None)
    rotated = next((d for d in record.detections if d.obb is not None), None)
    imported = next((d.import_id for d in record.detections if d.import_id is not None), None)
    item: dict[str, Any] = {
        'id': crop_id,
        'crop_id': crop_id,
        'image_id': to_wire(record.image_id),
        'bbox_norm': list(s.bbox),
        'class_id': s.class_id,
        'class_name': record.class_name or '',
        'class_source': s.class_source or '',
        'confidence': None if s.class_confidence is None else float(s.class_confidence),
        'class_confidence': label_conf,
        'class_confidence_source': label_conf_source,
        'label_source': s.label_source or '',
        'label_validated': bool(s.class_validated or s.region_validated),
        'class_validated': s.class_validated,
        'class_unresolved': s.class_unresolved,
        **class_provenance(record),
        'class_labeled_at': class_labeled_at(record),
        'vlm_confidence': s.vlm_confidence,
        **vlm_provenance(record),
        'vlm_class_attempted_at': _iso(vlm.created_at) if vlm else None,
        'vlm_class_empty_reason': vlm.empty_reason if vlm else None,
        'vlm_raw_class': raw_class,
        'vlm_proposed_class_id': vlm_class_id,
        'vlm_proposed_class_name': vlm_class_name,
        **proposed,
        **display_name_of(named, str(proposed['proposed_class_name'])),
        'needs_new_class': s.needs_new_class,
        'needs_new_class_note': record.provenance.new_class_note,
        'embedding_states': dict(record.provenance.embedding_states),
        'cluster': cluster_ref(record),
        'class_excluded': s.excluded,
        'excluded_reason': s.excluded_reason,
        'excluded_at': _iso(s.excluded_at),
        'review_dismissed_at': _iso(s.review_dismissed_at),
        'source': record.photo_source or '',
        'test_holdout': s.holdout,
        'label_locked': label_locked,
        'import_ids': [str(i) for i in s.import_ids or ()],
        'dataset_split': record.dataset_split,
        'proposed_by_import': None if imported is None else str(imported),
        'on_negative_frame': record.on_negative_frame,
        **import_provenance(record),
        'proposal_chain': proposal_chain(record),
        **_record_origin(record),
        'combine_conflict': s.combine_conflict,
        'crop_rank_in_image': s.rank,
        'crop_area_norm': s.area,
        'blur_lap_ratio': detection.blur_lap_ratio if detection else None,
        'clarity_label': clarity_label(detection.blur_lap_ratio if detection else None),
        'exposure_label': exposure_label(
            detection.exposure_dark if detection else None,
            detection.exposure_bright if detection else None,
        ),
        'rank_label': rank_label(s.rank),
        'proposal_name': named['proposal_name'],
        'detector_class_name': s.detector_class_name,
        'detector_class_id': detection.class_id if detection else None,
        'detector_confidence': s.detector_confidence,
        'source_prompt': open_vocab.prompt if open_vocab else None,
        **open_vocab_provenance(record),
        'mask_polygon': _outline(open_vocab.mask_polygon if open_vocab else None),
        'keypoints': _triples(pose.keypoints if pose else None),
        'obb_corners': _outline(rotated.obb if rotated else None),
        **_classifier_suggestion(record),
        **_record_probe(record, probe_floor),
        **_record_scores(record),
        **score_provenance(record),
        'near_dup_group_id': None if group is None else to_wire(group.lineage_id),
        'near_dup_group_size': None if group is None else group.group_size,
        'near_dup_is_representative': None if group is None else group.is_representative,
        'updated_at': _iso(s.updated_at) or '',
        'geometry_revision': s.geometry_revision,
        'geometry_source': s.geometry_source,
        'geometry_locked': editor_locked,
        'lock_label': _lock_label(record, import_geometry=import_geometry),
        'thumbnail_url': crop_thumbnail_url(
            prefix, crop_id, record.cache_key, crop_revision(s.bbox)
        ),
        'preview_url': crop_preview_url(prefix, crop_id, record.cache_key, crop_revision(s.bbox)),
        'item_text_lines': _record_lines(record),
        'audit_sample': True if s.audit_sample else None,
        'audit_outcome': s.audit_outcome,
        **audit_provenance(record),
        **_record_region(record, boxes),
        'region_count': s.region_count,
        'region_rejected_count': s.region_rejected_count,
        'region_max_score': s.region_max_score,
        'region_set_complete': s.region_set_complete,
        'region_revision': s.region_revision,
    }
    if label is None and any(not b.text for b in boxes):
        label = slot_label()
    item['region_boxes'] = [
        region_box_to_wire(
            {'bbox_norm': list(s.bbox)},
            box,
            crop_id=crop_id,
            prefix=prefix,
            cache_key=record.cache_key,
            ordinal=n,
            label=label,
        )
        for n, box in enumerate(boxes, start=1)
    ]
    item['capture'] = _record_capture(record)
    item['assist'] = _record_assist(record, {b['box_id'] for b in item['region_boxes']})
    return item


def serialize_records(records: Sequence[ItemRecord], *, probe_floor: float) -> list[dict[str, Any]]:
    """:func:`serialize_record` over a page with the project base and the region slot label
    looked up once for the page, not once per row."""
    prefix, label = _api_prefix(), slot_label()
    return [
        serialize_record(r, probe_floor=probe_floor, api_prefix=prefix, label=label)
        for r in records
    ]


def serialize_record_detail(
    record: ItemRecord,
    *,
    probe_floor: float,
    api_prefix: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """:func:`serialize_record` with the whole capture block, for ``GET /crops/{id}``: a list row
    carries the two capture times only."""
    item = serialize_record(record, probe_floor=probe_floor, api_prefix=api_prefix, label=label)
    c = record.capture
    if c is not None:
        item['capture'] = capture_to_wire(
            {name: _iso(v) if hasattr(v, 'isoformat') else v for name, v in vars(c).items()}
        )
    return item


__all__ = [
    'record_box',
    'serialize_record',
    'serialize_record_detail',
    'serialize_records',
    'text_shown',
]
