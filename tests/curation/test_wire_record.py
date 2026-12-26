"""The wire item of a typed record: the same keys as the document serializer, no server path."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from dataclasses import fields
from typing import Any

import pytest

from src.db.repos.item_records import (
    AssistRecord,
    BoxRecord,
    BoxTextRecord,
    CaptureRecord,
    DetectionRecord,
    ItemRecord,
    ItemStateRecord,
    OpinionRecord,
    ProbeRecord,
    RegionResultRecord,
    ScoreRecord,
    TextLineRecord,
)
from src.db.repos.near_dup import PhotoGroup
from src.domain.item_geometry import crop_revision
from src.domain.item_origin import ItemOrigin
from src.routers.curation._item_models import ItemDoc
from src.services.curation.wire import serialize_record, serialize_records


NOW = dt.datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=dt.UTC)
SERVER_PATH_KEYS = frozenset({'image_path', 'source_image_path'})


def _state(**over: Any) -> ItemStateRecord:
    base: dict[str, Any] = {
        f.name: None for f in fields(ItemStateRecord)
    } | {
        'photo_key': 100, 'crop_id': uuid.UUID(int=7), 'bbox': [0.1, 0.2, 0.3, 0.4], 'area': 0.04,
        'rank': 1, 'geometry_source': 'detector', 'geometry_revision': 2, 'class_validated': False,
        'class_unresolved': False, 'vlm_suggestion_dismissed': False, 'needs_new_class': False,
        'excluded': False, 'holdout': False, 'audit_sample': False, 'combine_conflict': False,
        'region_validated': False, 'region_count': 0, 'region_rejected_count': 0,
        'region_revision': 0, 'region_seen_seq': 0, 'geometry_pinned': False, 'created_at': NOW,
        'updated_at': NOW, 'vlm_class_empty': False,
    }  # fmt: skip
    return ItemStateRecord(**(base | over))


def _record(**over: Any) -> ItemRecord:
    state = over.pop('state', None) or _state()
    base: dict[str, Any] = {
        'item_key': 5, 'crop_id': state.crop_id, 'photo_key': 100, 'image_id': uuid.UUID(int=9),
        'cache_key': 'aaaaaaaaaaaa', 'photo_source': 'camera', 'class_name': 'car', 'state': state,
    }  # fmt: skip
    return ItemRecord(**(base | over))


def test_the_record_wire_has_every_key_of_the_item_wire_but_the_server_paths() -> None:
    wired = serialize_record(_record(), api_prefix='/p')
    assert set(ItemDoc.model_fields) == set(wired)


def test_the_wire_serves_public_ids_and_no_server_path_or_key() -> None:
    state = _state(class_id=3, class_source='human', class_validated=True)
    wired = serialize_record(_record(state=state), api_prefix='/p')
    assert wired['crop_id'] == uuid.UUID(int=7).hex
    assert wired['image_id'] == uuid.UUID(int=9).hex
    assert not SERVER_PATH_KEYS & set(wired)
    assert 'item_key' not in wired
    assert 'photo_key' not in wired
    text = json.dumps(wired)
    assert 'storage_key' not in text
    token = crop_revision([0.1, 0.2, 0.3, 0.4])
    assert wired['thumbnail_url'] == (
        f'/p/crops/{wired["crop_id"]}/thumbnail?v={token}&c=aaaaaaaaaaaa'
    )
    assert wired['preview_url'] == f'/p/crops/{wired["crop_id"]}/preview?v={token}&c=aaaaaaaaaaaa'


def test_the_class_comes_from_the_registry_name_and_the_state() -> None:
    state = _state(class_id=3, class_source='human', class_validated=True, class_confidence=0.9)
    wired = serialize_record(_record(state=state), api_prefix='')
    assert wired['class_name'] == 'car'
    assert wired['class_id'] == 3
    assert wired['label_validated'] is True
    assert wired['display_name'] == 'car'
    assert wired['display_name_kind'] == 'class'
    assert wired['class_confidence'] is None  # a person's label has no machine confidence


def test_an_unclassed_item_is_named_by_the_detector() -> None:
    state = _state(detector_class_name='traffic light', detector_confidence=0.7)
    wired = serialize_record(_record(state=state, class_name=None), api_prefix='')
    assert wired['class_name'] == ''
    assert wired['display_name'] == 'traffic light'
    assert wired['display_name_kind'] == 'detector'
    assert wired['detector_confidence'] == 0.7


def test_a_vlm_suggestion_is_proposed_until_a_person_dismisses_it() -> None:
    state = _state(class_id=3, class_source='vlm', vlm_confidence='high')
    wired = serialize_record(_record(state=state), api_prefix='')
    assert wired['vlm_proposed_class_id'] == 3
    assert wired['vlm_proposed_class_name'] == 'car'
    assert wired['class_confidence_source'] == 'vlm'
    dismissed = serialize_record(
        _record(state=_state(class_id=3, class_source='vlm', vlm_suggestion_dismissed=True)),
        api_prefix='',
    )
    assert dismissed['vlm_proposed_class_id'] is None
    assert dismissed['proposed_class_name'] == ''


def _vlm_opinion(**over: Any) -> OpinionRecord:
    base: dict[str, Any] = {f.name: None for f in fields(OpinionRecord)} | {
        'source': 'vlm', 'analyser_id': 1, 'outcome': 'answered', 'created_at': NOW,
    }  # fmt: skip
    return OpinionRecord(**(base | over))


def test_a_new_class_proposal_is_proposed_by_name_with_no_class_id() -> None:
    state = _state(class_source='vlm_new_class_pending')
    opinion = _vlm_opinion(proposed_class='gizmo')
    wired = serialize_record(_record(state=state, opinions=(opinion,)), api_prefix='')
    assert (wired['vlm_proposed_class_id'], wired['vlm_proposed_class_name']) == (None, 'gizmo')
    assert (wired['proposed_class_id'], wired['proposed_class_name']) == (None, 'gizmo')


def test_the_proposal_falls_back_to_the_current_class_without_a_suggestion() -> None:
    state = _state(class_id=3, class_source='vlm_unmatched')
    opinion = _vlm_opinion(raw_class='mystery', proposed_class='stale')
    wired = serialize_record(_record(state=state, opinions=(opinion,)), api_prefix='')
    assert (wired['vlm_proposed_class_id'], wired['vlm_proposed_class_name']) == (None, None)
    assert (wired['proposed_class_id'], wired['proposed_class_name']) == (3, 'mystery')


def test_the_lock_rule_is_the_folded_state() -> None:
    assert serialize_record(_record(), api_prefix='')['label_locked'] is False
    held = serialize_record(_record(state=_state(holdout=True)), api_prefix='')
    assert held['label_locked'] is True
    assert held['test_holdout'] is True
    assert held['lock_label'] == 'In the test holdout'
    assert held['geometry_locked'] is True
    drawn = serialize_record(_record(state=_state(geometry_source='human')), api_prefix='')
    assert drawn['label_locked'] is True
    assert drawn['geometry_locked'] is False
    assert drawn['lock_label'] == 'Set by a person'


def test_boxes_texts_capture_scores_and_lines_are_served() -> None:
    box = BoxRecord(
        box_id='b1', box_key=70, bbox=[0.1, 0.1, 0.2, 0.2], state='accepted', score=0.9,
        detector='d', detector_version='1', source=None, bbox_correct=None, confidence=None,
        rejection_reason=None, text='ABC123', text_source='ocr', text_choice=None,
        text_disagreement=None, text_fold='abc123', ordinal=0, detected_at=NOW,
        text_reader='paddleocr_rec_trt_uint8', text_reader_version='1',
        texts=(BoxTextRecord('ocr', 3, 'ABC123', 'abc 123', 'frame', None, 0.9, 0.8, None, None),),
    )  # fmt: skip
    record = _record(
        boxes=(box,),
        capture=CaptureRecord(
            1, NOW, None, None, None, None, None, None, None, None, None, None, None, 'ok', False
        ),
        scores=(ScoreRecord('mistakenness', 4, 0.6, NOW), ScoreRecord('uniqueness', 4, 0.2, NOW)),
        probe=ProbeRecord(4, 'bus', None, 1.2, 0.95, 0.5, NOW, True),
        text_lines=(TextLineRecord(2, 0, 'hello', None, [0, 0, 1, 1], None, None, 0.8, 0.3, None),),
        detections=(
            DetectionRecord(
                1, [0, 0, 1, 1], 'car', 3, 0.8, 'Car', None, 0.5, None, None, None, None, None
            ),
        ),
    )
    wired = serialize_record(record, api_prefix='/p', label='Plate')
    assert wired['region_count'] == 0
    [served] = wired['region_boxes']
    assert served['box_id'] == 'b1'
    assert served['text'] == 'ABC123'
    assert served['text_ocr'] == 'ABC123'
    assert (served['text_reader'], served['text_reader_version']) == (
        'paddleocr_rec_trt_uint8',
        '1',
    )
    assert served['thumbnail_url'] == (
        f'/p/crops/{wired["crop_id"]}/region_thumbnail?box_id=b1&c=aaaaaaaaaaaa'
    )
    assert wired['capture'] == {
        **dict.fromkeys(wired['capture']),
        'taken_local': NOW.isoformat(),
    }
    assert wired['mistakenness_score'] == 0.6
    assert wired['uniqueness_score'] == 0.2
    assert wired['probe_pred_class'] == 'bus'
    assert wired['probe_disagreement'] is True
    assert wired['probe_actionable'] is True
    assert wired['item_text_lines'] == [
        {'text': 'hello', 'box_norm': [0, 0, 1, 1], 'confidence': 0.8, 'rel_height': 0.3}
    ]
    assert wired['proposal_name'] == 'Car'
    assert wired['blur_lap_ratio'] == 0.5
    assert wired['clarity_label'] is not None


@pytest.mark.parametrize('disagrees', [False, True])
def test_the_probe_badge_is_the_databases_answer_not_a_comparison_of_names(disagrees: bool) -> None:
    """The probe's ``car`` and the item's ``automobile``: whether they are one class is what the
    Disagreements tab's own SQL said."""
    record = _record(
        class_name='automobile',
        state=_state(class_id=1),
        probe=ProbeRecord(4, 'car', None, 1.2, 0.95, 0.5, NOW, disagrees),
    )
    wired = serialize_record(record, api_prefix='/p')
    assert wired['probe_disagreement'] is disagrees


def _box(box_id: str, state: str, score: float, reason: str | None) -> BoxRecord:
    return BoxRecord(
        box_id=box_id, box_key=70, bbox=[0.1, 0.1, 0.2, 0.2], state=state, score=score,
        detector='d', detector_version='1', source=None, bbox_correct=None, confidence=None,
        rejection_reason=reason, text=None, text_source=None, text_choice=None,
        text_disagreement=None, text_fold=None, ordinal=0, detected_at=NOW,
    )  # fmt: skip


def test_a_rejected_item_serves_the_reason_of_its_best_rejected_box() -> None:
    low = _box('b1', 'rejected', 0.4, 'verifier_no_verdict')
    best = _box('b2', 'rejected', 0.9, 'region_visible_elsewhere')
    state = _state(region_status='verify_rejected', region_rejected_count=2)
    wired = serialize_record(_record(state=state, boxes=(low, best)), api_prefix='')
    assert wired['region_rejection_reason'] == 'region_visible_elsewhere'

    kept = _box('b3', 'accepted', 0.5, None)
    state = _state(region_status='detected', region_count=1, region_rejected_count=1)
    wired = serialize_record(_record(state=state, boxes=(best, kept)), api_prefix='')
    assert wired['region_rejection_reason'] is None


def test_region_status_and_the_assist_answer_come_from_their_rows() -> None:
    result = RegionResultRecord(
        5,
        'accepted',
        'ok',
        True,
        NOW,
        'human',
        'v1',
        False,
        True,
        None,
        None,
        ['a', 'b'],
        True,
        NOW,
    )
    state = _state(region_status='accepted', region_verifier='human', region_validated=True)
    assist = AssistRecord(
        6, uuid.UUID(int=3), NOW, 'car', 'high', [{'key': 'k', 'value': 'v', 'confidence': 1}], []
    )
    wired = serialize_record(
        _record(state=state, region_result=result, assist=assist), api_prefix=''
    )
    assert wired['region_status'] == 'accepted'
    assert wired['region_reason'] == 'ok'
    assert wired['region_detector_chain'] == ['a', 'b']
    assert wired['region_verified_at'] == NOW.isoformat()
    assert wired['assist']['class_name'] == 'car'
    assert wired['assist']['run_id'] == uuid.UUID(int=3).hex
    assert wired['label_locked'] is True


def test_a_page_is_served_in_the_order_of_its_records() -> None:
    first = _record(crop_id=uuid.UUID(int=1), state=_state(crop_id=uuid.UUID(int=1)))
    second = _record(crop_id=uuid.UUID(int=2), state=_state(crop_id=uuid.UUID(int=2)))
    pages = serialize_records([second, first], probe_floor=0.5)
    assert [p['crop_id'] for p in pages] == [uuid.UUID(int=2).hex, uuid.UUID(int=1).hex]


def test_the_item_serves_its_near_dup_group_from_the_record() -> None:
    lineage = uuid.UUID(int=500)
    grouped = serialize_record(_record(near_dup=PhotoGroup(lineage, 3, False)), api_prefix='/p')
    assert grouped['near_dup_group_id'] == lineage.hex
    assert grouped['near_dup_group_size'] == 3
    assert grouped['near_dup_is_representative'] is False
    alone = serialize_record(_record(), api_prefix='/p')
    assert alone['near_dup_group_id'] is None
    assert alone['near_dup_group_size'] is None
    assert alone['near_dup_is_representative'] is None


def test_a_combined_item_serves_its_origin_and_conflicts_and_another_serves_none() -> None:
    origin = ItemOrigin('cars-b', uuid.UUID(int=77), 'val', ('a:1', 'b:2'), ('c:3',), 12.5)
    wired = serialize_record(_record(origin=origin), api_prefix='/p')
    assert wired['origin_t_s'] == 12.5
    assert wired['origin_project'] == 'cars-b'
    assert wired['origin_item_id'] == uuid.UUID(int=7).hex
    assert wired['origin_image_id'] == uuid.UUID(int=77).hex
    assert wired['origin_split'] == 'val'
    assert wired['combine_conflict_origins'] == ['a:1', 'b:2']
    assert wired['combine_merged_origins'] == ['c:3']
    plain = serialize_record(_record(), api_prefix='/p')
    assert (plain['origin_project'], plain['origin_item_id']) == (None, None)
    assert (plain['origin_image_id'], plain['origin_split']) == (None, None)
    assert plain['origin_t_s'] is None
    assert plain['combine_conflict_origins'] == []
    assert plain['combine_merged_origins'] == []


def test_the_classifiers_suggestion_is_served_whether_or_not_it_is_a_project_class() -> None:
    unknown = _vlm_opinion(source='classifier', raw_class='sports car', confidence=0.7)
    wired = serialize_record(_record(opinions=(unknown,)), api_prefix='')
    assert wired['classifier_class_name'] == 'sports car'
    assert wired['classifier_confidence'] == 0.7
    known = _vlm_opinion(source='classifier', raw_class='Car', class_name='car', confidence=0.9)
    served = ItemDoc.model_validate(serialize_record(_record(opinions=(known,)), api_prefix=''))
    assert (served.classifier_class_name, served.classifier_confidence) == ('Car', 0.9)
    none = serialize_record(_record(opinions=(_vlm_opinion(raw_class='van'),)), api_prefix='')
    assert (none['classifier_class_name'], none['classifier_confidence']) == (None, None)
