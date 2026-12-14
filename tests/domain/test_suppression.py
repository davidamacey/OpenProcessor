"""The suppression vocabulary: layering of settings and the refusal of fields a head cannot take."""

from __future__ import annotations

import pytest

from src.domain.suppression import SuppressionRefusedError, SuppressionSettings, refuse_unusable


def test_a_given_field_wins_and_a_missing_one_is_the_bases() -> None:
    mine = SuppressionSettings(conf=0.4, agnostic=False)
    base = SuppressionSettings(conf=0.25, iou=0.7, agnostic=True, max_det=300)
    assert mine.over(base) == SuppressionSettings(conf=0.4, iou=0.7, agnostic=False, max_det=300)
    assert SuppressionSettings().over(base) == base


def test_the_plan_object_names_only_the_fields_given() -> None:
    assert SuppressionSettings().to_json() == {}
    assert SuppressionSettings(conf=0.0, agnostic=False).to_json() == {
        'conf': 0.0,
        'agnostic': False,
    }
    assert SuppressionSettings().is_empty
    assert not SuppressionSettings(max_det=1).is_empty


def test_a_head_with_no_suppression_refuses_iou_and_agnostic_by_name() -> None:
    with pytest.raises(SuppressionRefusedError) as raised:
        refuse_unusable(SuppressionSettings(conf=0.3, iou=0.5), model='yolo26_small', has_nms=False)
    assert raised.value.field == 'iou'
    assert raised.value.code == 'suppression_not_supported'
    assert 'yolo26_small' in str(raised.value)
    with pytest.raises(SuppressionRefusedError) as raised:
        refuse_unusable(SuppressionSettings(agnostic=True), model='yolo26_small', has_nms=False)
    assert raised.value.field == 'agnostic'


def test_conf_and_max_det_are_fine_for_any_head_and_a_suppressing_head_takes_all(  # smoke: usable settings are not refused
) -> None:
    refuse_unusable(SuppressionSettings(conf=0.3, max_det=10), model='m', has_nms=False)
    refuse_unusable(SuppressionSettings(0.3, 0.5, True, 10), model='m', has_nms=True)
