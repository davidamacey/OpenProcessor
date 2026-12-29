"""Rules the wire item served when it was built from a search document, proved on
``serialize_record``: the lock labels, the box names and frames, the VLM confidence and answer
fields, the audit and region flags, the open-vocabulary outline, the assist block and the
searchable text lines."""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import fields
from typing import Any

import pytest

from curation.test_wire_record import NOW, _record, _state
from src.db.repos.item_records import (
    AssistRecord,
    BoxRecord,
    DetectionRecord,
    OpinionRecord,
    RegionResultRecord,
)
from src.domain.item_geometry import NOT_AN_OBJECT
from src.domain.item_text import item_text_lines, item_text_tokens, normalize_tokens
from src.domain.region_boxes import RegionBox, region_box_display_name
from src.routers.curation._item_models import ItemDoc
from src.services.curation.class_sources import VLM_CATEGORY_SCORE
from src.services.curation.image_boxes import record_box_views
from src.services.curation.wire import serialize_record
from src.services.detection.region_text import OcrLine


def _wire(**state: Any) -> dict[str, Any]:
    return serialize_record(_record(state=_state(**state)), api_prefix='/p')


def _box(box_id: str, bbox: list[float], **over: Any) -> BoxRecord:
    base: dict[str, Any] = dict.fromkeys(BoxRecord.__dataclass_fields__)
    base |= {'box_id': box_id, 'bbox': bbox, 'state': 'accepted', 'ordinal': 0, 'texts': ()}
    return BoxRecord(**(base | over))


def _opinion(**over: Any) -> OpinionRecord:
    base: dict[str, Any] = {f.name: None for f in fields(OpinionRecord)} | {
        'source': 'vlm', 'analyser_id': 1, 'outcome': 'answered', 'created_at': NOW,
    }  # fmt: skip
    return OpinionRecord(**(base | over))


def _detection(**over: Any) -> DetectionRecord:
    base: dict[str, Any] = {f.name: None for f in fields(DetectionRecord)} | {
        'analyser_id': 1, 'bbox': [0.1, 0.2, 0.3, 0.4],
    }  # fmt: skip
    return DetectionRecord(**(base | over))


# -- who set the box, and whether an automated writer may touch it ---------------------------

LOCKS: list[tuple[str, dict[str, Any], bool, str | None]] = [
    ('machine', {}, False, None),
    ('moved', {'geometry_source': 'human', 'geometry_revision': 2}, False, 'Set by a person'),
    (
        'deleted',
        {'excluded': True, 'excluded_reason': NOT_AN_OBJECT},
        True,
        'Deleted by a person',
    ),
    (
        'imported',
        {
            'class_source': 'external_label',
            'class_validated': True,
            'import_ids': [uuid.UUID(int=4)],
            'geometry_source': 'import',
        },
        True,
        'Set by an import',
    ),
    ('held_out', {'holdout': True}, True, 'In the test holdout'),
]


@pytest.mark.parametrize(('name', 'state', 'locked', 'label'), LOCKS, ids=[c[0] for c in LOCKS])
def test_the_wire_serves_the_geometry_facts(
    name: str, state: dict[str, Any], locked: bool, label: str | None
) -> None:
    wired = _wire(**state)
    assert wired['geometry_source'] == state.get('geometry_source', 'detector'), name
    assert wired['geometry_locked'] is locked
    assert wired['lock_label'] == label
    assert wired['geometry_revision'] == state.get('geometry_revision', 2)


def test_a_deleted_item_is_locked_to_automated_writers() -> None:
    wired = _wire(excluded=True, excluded_reason=NOT_AN_OBJECT)
    assert wired['label_locked'] is True
    assert wired['class_excluded'] is True


def test_a_moved_box_is_locked_to_automated_writers_but_not_to_the_editor() -> None:
    wired = _wire(geometry_source='human')
    assert wired['label_locked'] is True
    assert wired['geometry_locked'] is False


def test_the_item_box_view_carries_the_lock_and_the_revision() -> None:
    moved = _record(state=_state(geometry_source='human', geometry_revision=3))
    plain = _record(
        item_key=6,
        crop_id=uuid.UUID(int=8),
        state=_state(crop_id=uuid.UUID(int=8), geometry_revision=0),
    )
    first, second = record_box_views([moved, plain], {})
    assert (first.locked, first.lock_label, first.geometry_revision) == (
        False,
        'Set by a person',
        3,
    )
    assert (second.locked, second.lock_label, second.geometry_revision) == (False, None, 0)


def test_a_human_region_box_is_locked_and_a_detector_box_is_not() -> None:
    drawn = _box('b1', [0.2, 0.2, 0.4, 0.4], source='human', detector='human')
    found = _box('b2', [0.5, 0.5, 0.7, 0.7], source='detector')
    record = _record(boxes=(drawn, found))
    served = {
        b['box_id']: b['locked'] for b in serialize_record(record, api_prefix='')['region_boxes']
    }
    assert served == {'b1': True, 'b2': False}
    views = {v.box_id: v for v in record_box_views([record], {}) if v.kind == 'region'}
    assert (views['b1'].locked, views['b1'].lock_label) == (True, 'Set by a person')
    assert (views['b2'].locked, views['b2'].lock_label) == (False, None)


# -- the name a box is drawn with ------------------------------------------------------------


def test_a_region_box_is_named_by_its_text_else_the_slot_label_and_its_place() -> None:
    read = _box('b1', [0.2, 0.2, 0.3, 0.3], text='XY')
    unread = _box('b2', [0.3, 0.3, 0.4, 0.4], state='proposed')
    record = _record(boxes=(read, unread))
    names = [
        b['display_name']
        for b in serialize_record(record, api_prefix='', label='Plate')['region_boxes']
    ]
    assert names == ['XY', 'Plate 2']
    views = [v for v in record_box_views([record], {}) if v.kind == 'region']
    assert [(v.label, v.label_kind) for v in views] == [('XY', 'region'), ('Region 2', 'region')]


def test_the_pure_region_box_name_is_its_text_else_slot_label_and_order() -> None:
    read = RegionBox(box_id='b1', bbox_norm=(0, 0, 1, 1), state='accepted', text='ABC123')
    unread = RegionBox(box_id='b2', bbox_norm=(0, 0, 1, 1), state='proposed')
    assert region_box_display_name(read, slot_label='Plate', ordinal=1) == 'ABC123'
    assert region_box_display_name(unread, slot_label='Plate', ordinal=2) == 'Plate 2'


def test_the_item_box_view_is_named_like_the_item_wire() -> None:
    named = _record(state=_state(class_id=3, class_source='human'))
    detected = _record(
        item_key=6,
        crop_id=uuid.UUID(int=8),
        class_name=None,
        state=_state(crop_id=uuid.UUID(int=8), detector_class_name='person'),
    )
    nameless = _record(
        item_key=7,
        crop_id=uuid.UUID(int=9),
        class_name=None,
        state=_state(crop_id=uuid.UUID(int=9)),
    )
    got = [(v.label, v.label_kind) for v in record_box_views([named, detected, nameless], {})]
    assert got == [('car', 'class'), ('person', 'detector'), ('unlabeled', 'none')]


# -- a region box in the item-crop frame ------------------------------------------------------


def test_a_region_box_is_served_in_the_item_crop_frame() -> None:
    state = _state(bbox=[0.2, 0.4, 0.6, 0.8])  # 0.4 wide, 0.4 high
    served = serialize_record(
        _record(state=state, boxes=(_box('b1', [0.4, 0.6, 0.6, 0.8]),)), api_prefix=''
    )['region_boxes']
    assert served[0]['bbox_in_parent'] == pytest.approx([0.5, 0.5, 1.0, 1.0])
    wide = _state(bbox=[0.2, 0.4, 0.6, 0.6])  # twice as wide as high
    served = serialize_record(
        _record(state=wide, boxes=(_box('b1', [0.3, 0.45, 0.5, 0.55]),)), api_prefix=''
    )['region_boxes']
    assert served[0]['bbox_in_parent'] == pytest.approx([0.25, 0.25, 0.75, 0.75])


def test_the_crop_frame_is_null_when_the_item_box_has_no_area() -> None:
    state = _state(bbox=[0.5, 0.5, 0.5, 0.9])
    served = serialize_record(
        _record(state=state, boxes=(_box('b1', [0.4, 0.6, 0.6, 0.8]),)), api_prefix=''
    )['region_boxes']
    assert served[0]['bbox_in_parent'] is None


# -- the confidence next to a label ----------------------------------------------------------


def test_a_vlm_label_serves_the_vlm_category_score_and_keeps_the_detector_score() -> None:
    wired = _wire(class_id=3, class_source='vlm', vlm_confidence='low', class_confidence=0.946)
    assert wired['class_confidence'] == VLM_CATEGORY_SCORE['low']
    assert wired['class_confidence_source'] == 'vlm'
    assert wired['confidence'] == pytest.approx(0.946)


def test_a_classifier_label_serves_the_classifier_score() -> None:
    wired = _wire(class_id=3, class_source='secondary_model', class_confidence=0.61)
    assert wired['class_confidence'] == pytest.approx(0.61)
    assert wired['class_confidence_source'] == 'model'


@pytest.mark.parametrize(
    'source', ['human', 'human_move', 'class_merge', 'unlabeled_proposal', 'external_label']
)
def test_a_label_without_a_machine_confidence_serves_null(source: str) -> None:
    wired = _wire(class_id=3, class_source=source, class_confidence=0.9, vlm_confidence='high')
    assert (wired['class_confidence'], wired['class_confidence_source']) == (None, None)


def test_an_object_with_no_confidence_serves_null_and_not_zero() -> None:
    """A person's or an import's class has none; its tile read "0%" beside a checked label."""
    assert _wire(class_id=3, class_source='human', class_confidence=None)['confidence'] is None
    assert _wire(class_id=3, class_source='model', class_confidence=0.0)['confidence'] == 0.0


def test_an_unknown_or_missing_vlm_category_is_null_not_a_guess() -> None:
    for category in ('certain', None):
        wired = _wire(class_id=3, class_source='vlm', vlm_confidence=category, class_confidence=0.9)
        assert (wired['class_confidence'], wired['class_confidence_source']) == (None, None)


# -- the VLM's answer -------------------------------------------------------------------------


def test_an_unmatched_item_serves_the_vlm_answer_beside_its_class() -> None:
    record = _record(
        state=_state(class_id=3, class_source='vlm_unmatched'),
        opinions=(_opinion(raw_class='trike'),),
    )
    wired = serialize_record(record, api_prefix='')
    assert wired['vlm_raw_class'] == 'trike'
    assert wired['class_name'] == 'car'
    assert serialize_record(_record(), api_prefix='')['vlm_raw_class'] is None


def test_an_empty_answer_serves_the_attempt_and_its_reason() -> None:
    asked = dt.datetime(2026, 9, 24, 12, tzinfo=dt.UTC)
    opinion = _opinion(outcome='empty', empty_reason='no_match', created_at=asked)
    wired = serialize_record(_record(opinions=(opinion,)), api_prefix='')
    assert wired['vlm_class_attempted_at'] == asked.isoformat()
    assert wired['vlm_class_empty_reason'] == 'no_match'
    never = serialize_record(_record(), api_prefix='')
    assert (never['vlm_class_attempted_at'], never['vlm_class_empty_reason']) == (None, None)


# -- audit and region flags -------------------------------------------------------------------


def test_a_drawn_item_serves_its_audit_state_and_an_undrawn_one_serves_nulls() -> None:
    drawn = _wire(audit_sample=True, audit_outcome='vlm_wrong')
    assert drawn['audit_sample'] is True
    assert drawn['audit_outcome'] == 'vlm_wrong'
    undrawn = _wire()
    assert undrawn['audit_sample'] is None
    assert undrawn['audit_outcome'] is None


def test_an_auto_confirmed_region_is_on_the_wire_and_is_not_a_validated_label() -> None:
    result = RegionResultRecord(
        5, 'detected', None, False, None, None, None, True, True, None, None, [], False, NOW
    )
    wired = serialize_record(
        _record(state=_state(region_status='detected'), region_result=result), api_prefix=''
    )
    assert wired['region_auto_confirmed'] is True
    assert wired['region_validated'] is False
    assert wired['label_validated'] is False


# -- the group, the combine and the retired keys ----------------------------------------------


def test_no_retired_dup_key_is_served_and_a_plain_item_is_not_a_combine_conflict() -> None:
    wired = serialize_record(_record(), api_prefix='')
    assert [k for k in wired if k.startswith('dup_')] == []
    assert not [k for k in ItemDoc.model_fields if k.startswith('dup_')]
    assert wired['combine_conflict'] is False
    assert _wire(combine_conflict=True)['combine_conflict'] is True


# -- the open-vocabulary outline --------------------------------------------------------------


def test_an_open_vocabulary_item_serves_its_prompt_and_outline() -> None:
    flat = [0.1, 0.2, 0.3, 0.2, 0.3, 0.5]
    record = _record(
        detections=(_detection(prompt='traffic cone', mask_polygon=flat, class_name='cone'),)
    )
    wired = serialize_record(record, api_prefix='')
    assert wired['source_prompt'] == 'traffic cone'
    assert wired['mask_polygon'] == [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5]]


def test_an_ordinary_item_has_the_open_vocabulary_keys_with_null_values() -> None:
    wired = serialize_record(_record(detections=(_detection(),)), api_prefix='')
    assert [wired[k] for k in ('source_prompt', 'open_vocab_set', 'open_vocab_revision')] == [
        None
    ] * 3
    assert wired['mask_polygon'] is None


def test_a_pose_item_serves_its_key_points_as_triples() -> None:
    flat = [0.4, 0.3, 0.9, 0.6, 0.45, 0.2]
    record = _record(detections=(_detection(keypoints=flat, class_name='person'),))
    wired = serialize_record(record, api_prefix='')
    assert wired['keypoints'] == [[0.4, 0.3, 0.9], [0.6, 0.45, 0.2]]
    assert ItemDoc.model_validate(wired).keypoints == [[0.4, 0.3, 0.9], [0.6, 0.45, 0.2]]


def test_an_item_with_no_key_points_has_the_key_with_a_null_value() -> None:
    assert serialize_record(_record(detections=(_detection(),)), api_prefix='')['keypoints'] is None


def test_the_key_points_of_the_pose_detection_are_served_beside_the_detectors_own() -> None:
    """A person the detector and the pose model both found is one item with two detections."""
    flat = [0.1, 0.1, 1.0]
    record = _record(
        detections=(_detection(analyser_id=1), _detection(analyser_id=2, keypoints=flat))
    )
    assert serialize_record(record, api_prefix='')['keypoints'] == [[0.1, 0.1, 1.0]]


def test_an_item_of_a_rotated_box_serves_its_four_corners() -> None:
    flat = [0.9, 0.7, 0.9, 0.3, -0.1, 0.3, -0.1, 0.7]
    record = _record(detections=(_detection(), _detection(analyser_id=2, obb=flat)))
    wired = serialize_record(record, api_prefix='')
    assert wired['obb_corners'] == [[0.9, 0.7], [0.9, 0.3], [-0.1, 0.3], [-0.1, 0.7]]
    assert ItemDoc.model_validate(wired).obb_corners == wired['obb_corners']


def test_an_item_with_no_rotated_box_has_the_key_with_a_null_value() -> None:
    assert (
        serialize_record(_record(detections=(_detection(),)), api_prefix='')['obb_corners'] is None
    )


# -- the assist block -------------------------------------------------------------------------


def test_an_item_without_suggestions_has_a_null_assist() -> None:
    assert serialize_record(_record(), api_prefix='')['assist'] is None


def test_the_stored_assist_reaches_the_wire_and_drops_boxes_that_no_longer_exist() -> None:
    assist = AssistRecord(
        6,
        uuid.UUID(int=3),
        NOW,
        'sedan',
        'high',
        [{'key': 'make', 'value': 'acme', 'confidence': 'medium'}],
        [
            {
                'box_id': 'b1',
                'attributes': [{'key': 'rim', 'value': 'alloy', 'confidence': 'high'}],
            },
            {
                'box_id': 'gone',
                'attributes': [{'key': 'rim', 'value': 'steel', 'confidence': 'low'}],
            },
        ],
    )
    record = _record(assist=assist, boxes=(_box('b1', [0.1, 0.1, 0.5, 0.5]),))
    wired = serialize_record(record, api_prefix='')['assist']
    assert wired['class_name'] == 'sedan'
    assert wired['attributes'] == [{'key': 'make', 'value': 'acme', 'confidence': 'medium'}]
    assert [b['box_id'] for b in wired['boxes']] == ['b1']
    assert wired['boxes'][0]['attributes'][0]['value'] == 'alloy'
    ItemDoc.model_validate(serialize_record(record, api_prefix=''))


# -- the searchable item text ----------------------------------------------------------------

LINES = [
    OcrLine('ABC-1234', (0.30, 0.60, 0.55, 0.70), 0.93),
    OcrLine('Smith Motors', (0.28, 0.72, 0.58, 0.76), 0.81),
    OcrLine('F150', (0.10, 0.20, 0.20, 0.26), 0.66),
    OcrLine('~~', (0.5, 0.5, 0.6, 0.6), 0.9),
    OcrLine('blurry', (0.7, 0.1, 0.8, 0.2), 0.3),
]


def test_the_stored_lines_drop_unreadable_and_unsure_text_and_the_tokens_are_normalized() -> None:
    stored = item_text_lines(LINES, min_confidence=0.5)
    assert [ln['text'] for ln in stored] == ['ABC-1234', 'Smith Motors', 'F150']
    assert stored[0]['box_norm'] == [0.3, 0.6, 0.55, 0.7]
    assert stored[0]['confidence'] == 0.93
    assert stored[0]['rel_height'] == pytest.approx(0.1)
    assert item_text_tokens(stored) == [
        '1234', 'ABC', 'ABC1234', 'F150', 'MOTORS', 'SMITH', 'SMITHMOTORS',
    ]  # fmt: skip
    assert item_text_lines([], min_confidence=0.5) == []
    assert item_text_tokens([]) == []


def test_unicode_words_are_folded_to_tokens() -> None:
    assert normalize_tokens('Müller_straße 5') == ['MÜLLER', 'STRASSE', '5']


def test_an_item_with_no_text_lines_serves_an_empty_list() -> None:
    assert serialize_record(_record(), api_prefix='')['item_text_lines'] == []


# -- the sources a label can come from ---------------------------------------------------------


def test_a_classifier_source_is_recognised_by_the_profile_names_and_no_other_source_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.ingest_class_sources import classifier_class_sources, is_classifier_class_source
    from src.services.curation.class_sources import class_source_catalog

    monkeypatch.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'some_classifier')
    configured = classifier_class_sources()
    assert configured
    assert all(is_classifier_class_source(s) for s in configured)
    others = {e['id'] for e in class_source_catalog()} - configured
    assert not [s for s in others if is_classifier_class_source(s)]


def test_the_disagreement_queue_is_described_as_the_vlm_check() -> None:
    from src.services.curation.review_tabs import QUEUE_LABELS

    assert 'VLM' in QUEUE_LABELS['disagreements'][1]
