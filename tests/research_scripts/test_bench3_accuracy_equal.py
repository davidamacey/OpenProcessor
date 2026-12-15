"""accuracy_equal: agreement at IoU 0.9 by class name, COCO mAP through the bakeoff metrics, cosine, D1's two bars."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.curation.bakeoff.metrics import CocoMetrics
from scripts.research.bench3 import accuracy_equal as ae
from tests._fake_args import fake_as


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


def _face(box: list[float], emb: list[float]) -> dict:
    return {'box': box, 'embedding': emb, 'score': 0.9}


def test_faces_are_matched_by_box_and_compared_by_cosine() -> None:
    a = {'1': [_face([0.1, 0.1, 0.3, 0.3], [1.0, 0.0]), _face([0.5, 0.5, 0.7, 0.7], [0.0, 1.0])]}
    b = {'1': [_face([0.5, 0.5, 0.7, 0.7], [0.6, 0.8]), _face([0.1, 0.1, 0.3, 0.3], [1.0, 0.0])]}
    stats = ae.face_stats(a, b)
    assert stats['matched'] == 2
    assert stats['min_cosine'] == pytest.approx(0.8)
    assert stats['face_box_agreement'] == pytest.approx(1.0)


def test_a_face_the_other_stack_did_not_find_lowers_face_box_agreement_not_the_cosine() -> None:
    a = {'1': [_face([0.1, 0.1, 0.3, 0.3], [1.0, 0.0]), _face([0.5, 0.5, 0.7, 0.7], [0.0, 1.0])]}
    b = {'1': [_face([0.1, 0.1, 0.3, 0.3], [1.0, 0.0])]}
    stats = ae.face_stats(a, b)
    assert stats['min_cosine'] == pytest.approx(1.0)
    assert stats['face_box_agreement'] == pytest.approx(2 / 3)


def test_faces_with_no_match_at_all_are_refused() -> None:
    a = {'1': [_face([0.1, 0.1, 0.3, 0.3], [1.0, 0.0])]}
    b = {'1': [_face([0.6, 0.6, 0.9, 0.9], [1.0, 0.0])]}
    with pytest.raises(ae.AccuracyError, match='no face matched'):
        ae.face_stats(a, b)


def test_faces_of_different_photo_lists_are_refused() -> None:
    with pytest.raises(ae.AccuracyError, match='photo lists differ'):
        ae.face_stats({'1': []}, {'2': []})


def test_pair_verdict_passes_at_the_edges() -> None:
    v = ae.pair_verdict(agreement=0.98, map_a=0.500, map_b=0.503)
    assert v['equal_work'] is True
    assert v['failures'] == []


def test_pair_verdict_names_each_failure() -> None:
    faces = {'min_cosine': 0.99}
    v = ae.pair_verdict(agreement=0.97, map_a=0.50, map_b=0.54, faces=faces, cosine_bar=True)
    assert v['equal_work'] is False
    assert len(v['failures']) == 3


def test_the_cosine_bar_binds_only_where_the_caller_says_so() -> None:
    faces = {'min_cosine': 0.9}
    assert ae.pair_verdict(agreement=1.0, map_a=0.5, map_b=0.5, faces=faces)['equal_work'] is True
    assert (
        ae.pair_verdict(agreement=1.0, map_a=0.5, map_b=0.5, faces=faces, cosine_bar=True)[
            'equal_work'
        ]
        is False
    )


def test_d1_passes_when_fp16_holds_both_bars() -> None:
    v = ae.d1_verdict(
        map_fp16=0.4975,
        map_fp32=0.500,
        map_trt=0.4985,
        agree_fp32=0.99,
        agree_trt=0.985,
        non_finite_delta=0,
    )
    assert v['pass'] is True


@pytest.mark.parametrize(
    ('kw', 'needle'),
    [
        ({'map_fp16': 0.4949}, 'MLPerf'),
        ({'agree_fp32': 0.97}, 'agreement against our FP32'),
        ({'agree_trt': 0.97}, "agreement against v0.7.0's TensorRT"),
        ({'non_finite_delta': 3}, 'non-finite'),
    ],
)
def test_d1_fails_each_bar(kw: dict, needle: str) -> None:
    base = {
        'map_fp16': 0.4975,
        'map_fp32': 0.500,
        'map_trt': 0.4985,
        'agree_fp32': 0.99,
        'agree_trt': 0.985,
        'non_finite_delta': 0,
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
        'non_finite_delta': 0,
    }
    assert ae.d1_verdict(**ok)['pass'] is True
    assert ae.d1_verdict(**{**ok, 'map_trt': 0.5006})['pass'] is False


def test_a_borderline_score_is_not_a_disagreement() -> None:
    a = [_det('person', [0, 0, 100, 100], score=0.251)]
    b = [_det('person', [0, 0, 100, 100], score=0.249), _det('car', [5, 5, 50, 50], score=0.26)]
    assert not ae.photo_agrees(a, b, iou_thr=0.9, conf=0.25, margin=0.0)
    only_edge = [
        _det('person', [0, 0, 100, 100], score=0.251),
        _det('car', [5, 5, 50, 50], score=0.249),
    ]
    assert ae.photo_agrees(a, only_edge, iou_thr=0.9, conf=0.25, margin=0.05)


def test_a_clearly_scored_extra_box_is_still_a_disagreement() -> None:
    a = [_det('person', [0, 0, 100, 100], score=0.9)]
    b = [*a, _det('car', [5, 5, 50, 50], score=0.5)]
    assert not ae.photo_agrees(a, b, iou_thr=0.9, conf=0.25, margin=0.05)


def test_a_one_pixel_shift_of_a_small_box_is_a_disagreement_that_the_size_split_names() -> None:
    small_a = _det('person', [100, 100, 110, 110])
    small_b = _det('person', [101, 101, 111, 111])
    large = _det('car', [0, 0, 300, 300])
    a, b = {'1': [small_a, large]}, {'1': [small_b, large]}
    by_size = ae.agreement_by_size(a, b)
    assert by_size['small'] == 0.0
    assert by_size['large'] == 1.0
    assert by_size['medium'] is None


def test_size_classes_follow_the_coco_area_limits() -> None:
    assert ae.size_class([0, 0, 31, 31]) == 'small'
    assert ae.size_class([0, 0, 50, 50]) == 'medium'
    assert ae.size_class([0, 0, 100, 100]) == 'large'


def test_a_scorer_with_no_map_is_refused_not_read_as_zero() -> None:
    class _M:
        map_50_95 = None

    with pytest.raises(ae.AccuracyError, match='no mAP'):
        ae.map_of(fake_as(CocoMetrics, _M()), 'A')


def test_a_map_under_the_sanity_floor_is_refused() -> None:
    class _M:
        map_50_95 = 0.02

    with pytest.raises(ae.AccuracyError, match='sanity floor'):
        ae.map_of(fake_as(CocoMetrics, _M()), 'A')


def test_the_map_is_scored_on_the_evaluated_photos_only() -> None:
    gt = _gt()
    # a person on photo 2 that the stacks never ran on must not count as a miss
    gt['annotations'].append(
        {
            'id': 3,
            'image_id': 2,
            'category_id': 1,
            'bbox': [0, 0, 50, 50],
            'area': 2500,
            'iscrowd': 0,
        }
    )
    only_one = {'1': [_det('person', [10, 10, 110, 210])]}
    assert ae.coco_metrics(only_one, gt, ['person']).map_50_95 == pytest.approx(1.0)
    with pytest.raises(ae.AccuracyError, match='ground truth does not have'):
        ae.coco_metrics({'9': []}, gt, NAMES)


def _stack_file(tmp_path: Path, name: str, dets: dict, set_name: str = 'coco_val2017_2000') -> str:
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps({'set_name': set_name, 'detections': dets}))
    return f'{name}={path}'


def _run_pair(tmp_path: Path, stacks: list[str], extra: list[str] | None = None) -> int:
    gt = tmp_path / 'gt.json'
    gt.write_text(json.dumps(_gt()))
    names = tmp_path / 'names.json'
    names.write_text(json.dumps(NAMES))
    argv = ['pair', '--gt', str(gt), '--names', str(names), *(extra or [])]
    for s in stacks:
        argv += ['--stack', s]
    return ae.main(argv)


GOOD = {'1': [_det('person', [10, 10, 110, 210])], '2': [_det('car', [200, 100, 400, 300])]}
BAD = {'1': [], '2': [_det('car', [200, 100, 400, 300])]}


def test_cli_pair_gives_a_verdict_per_pair_and_exit_one_when_one_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stacks = [
        _stack_file(tmp_path, 'A', GOOD),
        _stack_file(tmp_path, 'B', GOOD),
        _stack_file(tmp_path, 'C', BAD),
    ]
    assert _run_pair(tmp_path, stacks) == 1
    out = json.loads(capsys.readouterr().out)
    assert out['pairs']['A-B']['equal_work'] is True
    assert out['pairs']['A-C']['equal_work'] is False
    assert out['pairs']['B-C']['equal_work'] is False
    assert 'not_equal_work' not in out
    assert out['bars']['agreement_min'] == 0.98


def test_cli_pair_marks_a_pair_private_unless_both_sets_are_public(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stacks = [
        _stack_file(tmp_path, 'A', GOOD),
        _stack_file(tmp_path, 'B', GOOD, set_name='set_p'),
        _stack_file(tmp_path, 'C', GOOD),
    ]
    assert _run_pair(tmp_path, stacks) == 0
    pairs = json.loads(capsys.readouterr().out)['pairs']
    assert pairs['A-C']['private'] is False
    assert pairs['A-B']['private'] is True
    assert pairs['B-C']['private'] is True


def test_cli_pair_with_a_file_that_names_no_set_is_private(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    anon = tmp_path / 'A.json'
    anon.write_text(json.dumps({'detections': GOOD}))
    stacks = [f'A={anon}', _stack_file(tmp_path, 'B', GOOD)]
    assert _run_pair(tmp_path, stacks) == 0
    assert json.loads(capsys.readouterr().out)['pairs']['A-B']['private'] is True


def test_cli_pair_applies_the_cosine_bar_to_b_c_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stacks = [_stack_file(tmp_path, s, GOOD) for s in 'ABC']
    box = [0.1, 0.1, 0.3, 0.3]
    emb = {
        'A': [1.0, 0.0],
        'B': [1.0, 0.0],
        'C': [0.8, 0.6],  # cosine 0.8 against A and B
    }
    extra = []
    for s, e in emb.items():
        f = tmp_path / f'faces_{s}.json'
        f.write_text(json.dumps({'faces': {'1': [{'box': box, 'embedding': e}], '2': []}}))
        extra += ['--faces', f'{s}={f}']
    assert _run_pair(tmp_path, stacks, extra) == 1
    pairs = json.loads(capsys.readouterr().out)['pairs']
    assert pairs['A-B']['equal_work'] is True
    assert pairs['A-C']['equal_work'] is True
    assert pairs['A-C']['faces']['min_cosine'] == pytest.approx(0.8)
    assert pairs['B-C']['equal_work'] is False


def test_cli_pair_refuses_a_run_whose_scorer_found_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty: dict[str, list[dict]] = {'1': [], '2': []}
    stacks = [_stack_file(tmp_path, 'A', empty), _stack_file(tmp_path, 'B', empty)]
    assert _run_pair(tmp_path, stacks) == 2
    assert 'sanity floor' in capsys.readouterr().err
