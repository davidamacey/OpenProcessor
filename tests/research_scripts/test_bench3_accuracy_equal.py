"""accuracy_equal: agreement at IoU 0.9 by class name, COCO mAP through the bakeoff metrics, cosine, D1's two bars."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.research.bench3 import accuracy_equal as ae


if TYPE_CHECKING:
    from pathlib import Path


NAMES = ['person', 'car']


def _det(cls: str, box: list[float], score: float = 0.9) -> dict:
    return {'class': cls, 'box': box, 'score': score}


def _gt() -> dict:
    def ann(i: int, img: int, cat: int, box: list[float]) -> dict:
        x1, y1, x2, y2 = box
        return {
            'id': i,
            'image_id': img,
            'category_id': cat,
            'bbox': [x1, y1, x2 - x1, y2 - y1],
            'area': (x2 - x1) * (y2 - y1),
            'iscrowd': 0,
        }

    return {
        'images': [{'id': 1, 'width': 640, 'height': 480}, {'id': 2, 'width': 640, 'height': 480}],
        'categories': [{'id': 1, 'name': 'person'}, {'id': 2, 'name': 'car'}],
        'annotations': [ann(1, 1, 1, [10, 10, 110, 210]), ann(2, 2, 2, [200, 100, 400, 300])],
    }


def test_iou_of_identical_and_disjoint_boxes() -> None:
    assert ae.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert ae.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert ae.iou([0, 0, 10, 10], [0, 0, 10, 5]) == pytest.approx(0.5)


def test_photo_agrees_when_every_box_pairs_by_class_at_iou_point_nine() -> None:
    a = [_det('person', [0, 0, 100, 100]), _det('car', [200, 200, 300, 300])]
    b = [_det('car', [201, 201, 300, 300]), _det('person', [0, 0, 100, 101])]
    assert ae.photo_agrees(a, b, iou_thr=0.9)


def test_photo_disagrees_on_class_by_name_even_at_the_same_box() -> None:
    assert not ae.photo_agrees(
        [_det('person', [0, 0, 100, 100])], [_det('car', [0, 0, 100, 100])], iou_thr=0.9
    )


def test_photo_disagrees_on_a_missing_box_or_a_loose_box() -> None:
    a = [_det('person', [0, 0, 100, 100])]
    assert not ae.photo_agrees(a, [*a, _det('person', [200, 200, 250, 250])], iou_thr=0.9)
    assert not ae.photo_agrees(a, [_det('person', [0, 0, 100, 80])], iou_thr=0.9)


def test_boxes_below_the_operating_score_are_ignored() -> None:
    a = [_det('person', [0, 0, 100, 100]), _det('car', [5, 5, 9, 9], score=0.01)]
    b = [_det('person', [0, 0, 100, 100])]
    assert ae.photo_agrees(a, b, iou_thr=0.9, conf=0.25)


def test_agreement_fraction_over_the_shared_photo_list() -> None:
    a = {
        '1': [_det('person', [0, 0, 10, 10])],
        '2': [],
        '3': [_det('car', [0, 0, 10, 10])],
        '4': [],
    }
    b = {'1': [_det('person', [0, 0, 10, 10])], '2': [], '3': [], '4': []}
    assert ae.agreement(a, b) == pytest.approx(0.75)


def test_agreement_refuses_different_photo_lists() -> None:
    with pytest.raises(ValueError, match='photo lists differ'):
        ae.agreement({'1': []}, {'2': []})


def test_map_of_perfect_detections_is_one_and_ap_small_is_reported() -> None:
    dets = {'1': [_det('person', [10, 10, 110, 210])], '2': [_det('car', [200, 100, 400, 300])]}
    m = ae.coco_metrics(dets, _gt(), NAMES)
    assert m.map_50_95 == pytest.approx(1.0)
    assert hasattr(m, 'ap_small')


def test_map_drops_with_a_wrong_box() -> None:
    dets = {'1': [_det('person', [300, 300, 400, 400])], '2': [_det('car', [200, 100, 400, 300])]}
    metrics = ae.coco_metrics(dets, _gt(), NAMES)
    assert metrics.map_50_95 is not None
    assert metrics.map_50_95 < 0.8


def test_classes_outside_the_names_are_dropped_not_indexed() -> None:
    dets = {'1': [_det('bicycle', [10, 10, 110, 210])], '2': []}
    assert ae.coco_metrics(dets, _gt(), NAMES).map_50_95 == 0.0


def test_min_cosine_over_rows() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([[1.0, 0.0], [0.6, 0.8]])
    assert ae.min_cosine(a, a) == pytest.approx(1.0)
    assert ae.min_cosine(a, b) == pytest.approx(0.8)


def test_min_cosine_refuses_misaligned_rows() -> None:
    with pytest.raises(ValueError, match='row counts differ'):
        ae.min_cosine(np.ones((2, 3)), np.ones((3, 3)))


def test_pair_verdict_passes_at_the_edges() -> None:
    v = ae.pair_verdict(agreement=0.98, map_a=0.500, map_b=0.503)
    assert v['equal_work'] is True
    assert v['failures'] == []


def test_pair_verdict_names_each_failure() -> None:
    v = ae.pair_verdict(agreement=0.97, map_a=0.50, map_b=0.54, min_cosine=0.99)
    assert v['equal_work'] is False
    assert len(v['failures']) == 3


def test_d1_passes_when_fp16_holds_both_bars() -> None:
    v = ae.d1_verdict(
        map_fp16=0.4975,
        map_fp32=0.500,
        map_trt=0.4985,
        agree_fp32=0.99,
        agree_trt=0.985,
        fallbacks_delta=0,
    )
    assert v['pass'] is True


@pytest.mark.parametrize(
    ('kw', 'needle'),
    [
        ({'map_fp16': 0.4949}, 'MLPerf'),
        ({'agree_fp32': 0.97}, 'agreement against our FP32'),
        ({'agree_trt': 0.97}, "agreement against v0.7.0's TensorRT"),
        ({'fallbacks_delta': 3}, 'fallbacks'),
    ],
)
def test_d1_fails_each_bar(kw: dict, needle: str) -> None:
    base = {
        'map_fp16': 0.4975,
        'map_fp32': 0.500,
        'map_trt': 0.4985,
        'agree_fp32': 0.99,
        'agree_trt': 0.985,
        'fallbacks_delta': 0,
    }
    v = ae.d1_verdict(**{**base, **kw})
    assert v['pass'] is False
    assert any(needle in f for f in v['failures']), v['failures']


def test_d1_fails_when_the_map_is_more_than_point_three_below_a_reference() -> None:
    ok: dict[str, Any] = {
        'map_fp16': 0.4975,
        'map_fp32': 0.5,
        'map_trt': 0.5,
        'agree_fp32': 1.0,
        'agree_trt': 1.0,
        'fallbacks_delta': 0,
    }
    assert ae.d1_verdict(**ok)['pass'] is True
    assert ae.d1_verdict(**{**ok, 'map_trt': 0.5006})['pass'] is False


def test_cli_pair_reports_not_equal_work_with_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gt = tmp_path / 'gt.json'
    gt.write_text(json.dumps(_gt()))
    names = tmp_path / 'names.json'
    names.write_text(json.dumps(NAMES))
    good = {
        'detections': {
            '1': [_det('person', [10, 10, 110, 210])],
            '2': [_det('car', [200, 100, 400, 300])],
        }
    }
    bad = {'detections': {'1': [], '2': [_det('car', [200, 100, 400, 300])]}}
    for name, doc in (('A', good), ('B', good), ('C', bad)):
        (tmp_path / f'{name}.json').write_text(json.dumps(doc))
    code = ae.main(
        ['pair', '--gt', str(gt), '--names', str(names)]
        + [x for s in 'ABC' for x in ('--stack', f'{s}={tmp_path / (s + ".json")}')]
    )
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out['pairs']['A-B']['equal_work'] is True
    assert out['pairs']['A-C']['equal_work'] is False
    assert out['not_equal_work'] == ['C']
