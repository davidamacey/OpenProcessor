"""The real-weights parity tools (``real_inputs``, ``real_oracle``, ``real_compare``): the matching, the
judging and the file formats a harness run depends on. CPU only, synthetic arrays."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.native_parity import (
    oracle_yolo_task,
    real_compare,
    real_faces,
    real_inputs,
    real_oracle,
    run_real,
)
from scripts.native_parity._common import load_profile, save_npz


if TYPE_CHECKING:
    from collections.abc import Callable


def _rows(n_images: int = 2) -> np.ndarray:
    """Two rows per image in the harness layout ``[n][300][6]``: a box, a score, a class."""
    rows = np.zeros((n_images, real_compare.MAX_ROWS, 6), dtype=np.float32)
    for k in range(n_images):
        rows[k, 0] = [10, 10, 110, 90, 0.9, 1]
        rows[k, 1] = [200, 50, 300, 250, 0.4, 3]
    return rows


def _write(tmp_path: Path, rows: np.ndarray, name: str = 'got') -> str:
    prefix = str(tmp_path / name)
    rows.astype('<f4').tofile(f'{prefix}.f32')
    return prefix


def test_matching_pairs_rows_by_class_and_overlap_not_by_position() -> None:
    ref, got = _rows(1)[0], _rows(1)[0][::-1].copy()
    pairs, missing, extra = real_compare.match(ref, got, 0.25)
    assert (missing, extra) == (0, 0)
    assert sorted((i, j) for i, j, _ in pairs) == [(0, 299), (1, 298)]


def test_a_row_of_another_class_or_a_shifted_box_is_missing_and_extra() -> None:
    ref = _rows(1)[0]
    got = ref.copy()
    got[0, 5] = 7  # the class
    got[1, :4] += 60  # the box
    _, missing, extra = real_compare.match(ref, got, 0.25)
    assert (missing, extra) == (2, 2)


def test_yolo_report_of_identical_rows_has_no_difference_and_bit_identical_batch_one(
    tmp_path: Path,
) -> None:
    rows = _rows()
    prefix = _write(tmp_path, rows)
    rows[:1].astype('<f4').tofile(f'{prefix}b1.f32')
    report = real_compare.yolo_report({'rows': rows}, prefix, 'detect')
    assert report['s0.25.rows_found'] == 4
    assert (report['s0.25.box_max_abs_px'], report['s0.25.score_max_abs']) == (0.0, 0.0)
    assert report['bi1.first_image_rows_bit_identical'] == 1.0


def test_a_planted_score_and_box_error_shows_in_the_figures(tmp_path: Path) -> None:
    ref = _rows()
    got = ref.copy()
    got[1, 0, 4] += 2e-3
    got[0, 1, 2] += 0.5
    report = real_compare.yolo_report({'rows': ref}, _write(tmp_path, got), 'detect')
    assert report['s0.25.score_max_abs'] == pytest.approx(2e-3, rel=1e-3)
    assert report['s0.25.box_max_abs_px'] == pytest.approx(0.5)
    assert report['s0.25.rows_missing'] == 0


def test_a_missing_row_is_counted_and_a_changed_first_image_breaks_bit_identity(
    tmp_path: Path,
) -> None:
    ref = _rows()
    got = ref.copy()
    got[0, 1] = 0
    prefix = _write(tmp_path, got)
    ref[:1].astype('<f4').tofile(f'{prefix}b1.f32')
    report = real_compare.yolo_report({'rows': ref}, prefix, 'detect')
    assert report['s0.25.rows_missing'] == 1
    assert report['bi1.first_image_rows_bit_identical'] == 0.0


def test_mask_and_keypoint_figures_come_from_the_matched_rows(tmp_path: Path) -> None:
    ref_rows = _rows(1)
    h = w = 8
    masks = np.zeros((1, real_compare.MASKS, h, w), dtype=np.uint8)
    masks[0, 0, :4] = 1
    got_masks = masks.copy()
    got_masks[0, 0, 3] = 0  # one row of four of the mask lost
    prefix = _write(tmp_path, ref_rows)
    got_masks.tofile(f'{prefix}.masks.u8')
    report = real_compare.yolo_report({'rows': ref_rows, 'masks': masks}, prefix, 'segment')
    assert report['s0.25.mask_iou_min'] == pytest.approx(0.75)
    assert report['s0.25.mask_pixels_differing_max'] == pytest.approx(8 / 64)

    kpts = np.zeros((1, real_compare.MAX_ROWS, 2, 3), dtype=np.float32)
    kpts[0, 0] = [[5, 6, 0.9], [7, 8, 0.8]]
    got = kpts.copy()
    got[0, 0, 1, 0] += 0.25
    got.reshape(1, real_compare.MAX_ROWS, 6).tofile(f'{prefix}.kpts.f32')
    report = real_compare.yolo_report({'rows': ref_rows, 'keypoints': kpts}, prefix, 'pose')
    assert report['s0.25.kpt_xy_max_abs_px'] == pytest.approx(0.25)
    assert report['s0.25.kpt_visibility_max_abs'] == 0.0


def test_the_embedding_gate_passes_equal_vectors_and_fails_a_rotated_one(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(4, 16)).astype(np.float32)
    ref = tmp_path / 'ref.npz'
    save_npz(ref, {'out0': vectors})
    good, bad = tmp_path / 'good.f32', tmp_path / 'bad.f32'
    vectors.astype('<f4').tofile(good)
    rotated = vectors.copy()
    rotated[2] = np.roll(rotated[2], 1)
    rotated.astype('<f4').tofile(bad)
    args = ['embed', '--ref', str(ref), '--dim', '16']
    assert real_compare.main([*args, '--cand', str(good), '--alone', str(good)]) == 0
    assert real_compare.main([*args, '--cand', str(bad)]) == 1


def test_a_candidate_of_the_wrong_size_is_an_input_error_not_a_pass(tmp_path: Path) -> None:
    ref = tmp_path / 'ref.npz'
    save_npz(ref, {'out0': np.ones((2, 8), dtype=np.float32)})
    cand = tmp_path / 'cand.f32'
    np.ones(10, dtype='<f4').tofile(cand)
    assert real_compare.main(['embed', '--ref', str(ref), '--cand', str(cand), '--dim', '8']) == 2


def test_ctc_reading_collapses_repeats_and_drops_blanks() -> None:
    probs = np.zeros((1, 6, 4), dtype=np.float32)
    for step, cls in enumerate([0, 2, 2, 0, 2, 3]):
        probs[0, step, cls] = 1.0
    assert real_compare.ctc_texts(probs).tolist() == ['2 2 3']


def test_bit_identity_tells_one_ulp_from_equal() -> None:
    a = np.array([1.0, 2.0], dtype=np.float32)
    assert real_compare.bit_identity(a, a.copy())
    assert not real_compare.bit_identity(a, np.nextafter(a, np.float32(3)))


def test_the_letterbox_keeps_the_aspect_and_fills_with_114() -> None:
    wide = np.full((50, 100, 3), 7, dtype=np.uint8)
    out = real_inputs._letterbox(wide, 64)
    assert out.shape == (64, 64, 3)
    assert (out[0] == real_inputs.LETTERBOX_FILL).all()
    assert (out[32] == 7).all()


def test_a_rect_letterbox_fits_each_axis_to_its_own_side_and_centres_the_rest() -> None:
    wide = np.full((50, 100, 3), 7, dtype=np.uint8)
    out = real_inputs._letterbox(wide, (48, 80))
    assert out.shape == (48, 80, 3)
    # 100 x 50 into 80 wide, 48 high: scale 0.8, 80 x 40, margin of 4 rows above and below
    assert (out[3] == real_inputs.LETTERBOX_FILL).all()
    assert (out[4] == 7).all()
    assert (out[43] == 7).all()
    assert (out[44] == real_inputs.LETTERBOX_FILL).all()
    tall = np.full((100, 50, 3), 9, dtype=np.uint8)
    out = real_inputs._letterbox(tall, (80, 48))
    assert out.shape == (80, 48, 3)
    assert (out[:, 3] == real_inputs.LETTERBOX_FILL).all()
    assert (out[:, 4] == 9).all()


def test_the_wider_letterbox_and_the_head_split_follow_the_rect_input() -> None:
    # 1000 x 500 (h x w) photo into 384 x 640: scale 0.384, 384 x 192, margin of 224 columns each side
    scale, nh, nw, top, left = real_faces._fit(1000, 500, (384, 640))
    assert (scale, nh, nw, top, left) == (0.384, 384, 192, 0, 224)
    # the heads of a 384 x 640 input: (48 x 80 + 24 x 40 + 12 x 20) cells, two anchors each, 15 values
    cells = (48 * 80 + 24 * 40 + 12 * 20) * 2
    flat = np.arange(cells * 15, dtype=np.float32)
    levels = real_faces._split_all(flat[None], (384, 640))
    assert [lv['scores'].shape for lv in levels] == [(7680, 1), (1920, 1), (480, 1)]
    assert [lv['points'].shape for lv in levels] == [(7680, 10), (1920, 10), (480, 10)]


def test_a_size_is_read_as_height_by_width_and_a_bad_one_is_refused() -> None:
    from scripts.native_parity._common import GateInputError, parse_hw

    assert parse_hw('384x640') == (384, 640)
    for bad in ('640', '0x64', 'axb', '64x64x3', '-4x8'):
        with pytest.raises(GateInputError):
            parse_hw(bad)


def test_a_family_is_written_planar_with_its_sources_and_read_back(tmp_path: Path) -> None:
    images = [np.full((4, 6, 3), v, dtype=np.uint8) for v in (1, 2)]
    images[1][:, :, 2] = 9
    planes = real_inputs._planar(images)
    real_inputs.write_family(tmp_path, 'demo', planes, ['a.jpg', 'b.jpg'])
    back = real_oracle.read_planes(tmp_path / 'demo')
    assert back.shape == (2, 3, 4, 6)
    assert (back[1, 2] == 9).all()
    assert (back[1, 0] == 2).all()


def test_a_family_that_is_not_planar_uint8_is_refused(tmp_path: Path) -> None:
    from scripts.native_parity._common import GateInputError

    with pytest.raises(GateInputError):
        real_inputs.write_family(tmp_path, 'bad', np.zeros((1, 4, 4, 3), dtype=np.uint8), ['x'])


# ---- the tasks beside detection: the reference, the judges, the FP16 run, the inputs -------------------------------


@pytest.mark.parametrize(
    ('head', 'task'), [('OBB26', 'obb'), ('OBB', 'obb'), ('Classify', 'classify')]
)
def test_the_oracle_takes_the_rows_of_an_oriented_or_classification_model(
    monkeypatch: pytest.MonkeyPatch, head: str, task: str
) -> None:
    from weights import yolo  # on the path since the import of the oracle

    rows = np.arange(7, dtype=np.float32).reshape(1, 1, 7)
    model = SimpleNamespace(
        task=task, spec={'layers': [{'type': head}]}, model=None, torch_reference=None
    )
    monkeypatch.setattr(yolo, 'load_pt', lambda *_args: model)
    monkeypatch.setattr(yolo, '_torch_reference', lambda *_args: {'output': rows})
    images = np.zeros((2, 3, 4, 4), dtype=np.float32)
    for got in (
        oracle_yolo_task.run_oracle(Path('model.pt'), images, 16),
        real_oracle.yolo_arrays(Path('model.pt'), images.astype(np.uint8), 16),
    ):
        assert list(got) == ['rows']
        np.testing.assert_array_equal(got['rows'], np.concatenate([rows, rows]))


def _oriented() -> np.ndarray:
    """A long box and a square one, ``[1][300][7]``: ``x y w h score class angle``."""
    rows = np.zeros((1, real_compare.MAX_ROWS, 7), dtype=np.float32)
    rows[0, 0] = [100, 100, 80, 20, 0.9, 2, 0.3]
    rows[0, 1] = [300, 200, 40, 40, 0.6, 0, 1.2]
    return rows


def _judge(tmp_path: Path, ref: np.ndarray, got: np.ndarray, task: str, *more: str) -> int:
    """``real_compare.py yolo`` over a batch ``got`` and its first image alone."""
    save_npz(tmp_path / 'ref.npz', {'rows': ref})
    prefix = _write(tmp_path, got)
    got[:1].astype('<f4').tofile(f'{prefix}b1.f32')
    args = ['yolo', '--ref', str(tmp_path / 'ref.npz'), '--prefix', prefix, '--task', task]
    return real_compare.main([*args, *more])


def test_oriented_rows_are_held_to_the_box_and_score_bars(tmp_path: Path) -> None:
    assert _judge(tmp_path, _oriented(), _oriented(), 'obb') == 0
    moved = _oriented()
    moved[0, 1, 0] += 0.5
    assert _judge(tmp_path, _oriented(), moved, 'obb') == 1


def test_oriented_rows_are_matched_by_their_rotated_overlap(tmp_path: Path) -> None:
    turned = _oriented()
    turned[0, 0, 6] += np.pi / 2  # the same centre, size, score and class
    report = real_compare.yolo_report({'rows': _oriented()}, _write(tmp_path, turned), 'obb')
    assert (report['s0.25.rows_missing'], report['s0.25.rows_extra']) == (1, 1)
    nudged = _oriented()
    nudged[0, 1, 6] += 1e-3
    report = real_compare.yolo_report({'rows': _oriented()}, _write(tmp_path, nudged), 'obb')
    assert report['s0.25.rows_missing'] == 0
    assert report['s0.25.angle_max_abs_rad'] == pytest.approx(1e-3, rel=1e-3)


def test_a_reference_with_no_row_to_compare_is_an_input_error(tmp_path: Path) -> None:
    nothing = np.zeros((1, real_compare.MAX_ROWS, 6), dtype=np.float32)
    assert _judge(tmp_path, nothing, nothing.copy(), 'detect') == 2


def _probabilities() -> np.ndarray:
    return np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=np.float32)


def test_class_probabilities_are_held_to_the_score_bar(tmp_path: Path) -> None:
    assert _judge(tmp_path, _probabilities(), _probabilities(), 'classify') == 0
    off = _probabilities()
    off[1, 0] += 5e-4  # five times the bar, the order unchanged
    assert _judge(tmp_path, _probabilities(), off, 'classify') == 1


def test_another_best_class_or_another_class_count_never_passes(tmp_path: Path) -> None:
    ref = np.array([[0.50002, 0.49998]], dtype=np.float32)
    swapped = ref[:, ::-1].copy()  # within the score bar, the answer changed
    assert _judge(tmp_path, ref, swapped, 'classify') == 1
    assert _judge(tmp_path, ref, np.array([[0.5, 0.25, 0.25]], dtype=np.float32), 'classify') == 2


def test_a_classifier_alone_differing_from_its_batch_fails(tmp_path: Path) -> None:
    ref = _probabilities()
    save_npz(tmp_path / 'ref.npz', {'rows': ref})
    prefix = _write(tmp_path, ref)
    np.nextafter(ref[:1], np.float32(1)).astype('<f4').tofile(f'{prefix}b1.f32')
    args = ['yolo', '--ref', str(tmp_path / 'ref.npz'), '--prefix', prefix, '--task', 'classify']
    assert real_compare.main(args) == 1


def _with_fp16_checks(monkeypatch: pytest.MonkeyPatch, checks: list[dict[str, Any]]) -> None:
    profile = {**load_profile(), 'fp16_checks': checks}
    monkeypatch.setattr(real_compare, 'load_profile', lambda: profile)


def _check(family: str, figure: str, op: str, value: float) -> dict[str, Any]:
    name = f'fp16.{figure}'
    return {'id': f'{family}-{figure}', 'family': family, 'metric': name, 'op': op, 'value': value}


def test_an_fp16_run_of_a_task_with_no_bar_is_measured_and_never_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _with_fp16_checks(monkeypatch, [_check('obb', 'score_max_abs', '<=', 0.02)])
    assert _judge(tmp_path, _rows(), _rows(), 'pose', '--precision', 'fp16') == 2
    out = capsys.readouterr()
    assert 'fp16_checks' in out.err
    assert 's0.25.score_max_abs' in out.out


def test_an_fp16_run_is_judged_by_the_checks_of_its_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checks = [
        _check('pose', 'score_max_abs', '<=', 0.02),
        _check('pose', 'unmatched_confident', '<=', 0),
        _check('pose', 'images_all_matched_share', '>=', 0.98),
        _check('pose', 'min_iou', '>=', 0.95),
    ]
    _with_fp16_checks(monkeypatch, checks)
    near = _rows()
    near[0, 0, 4] -= 5e-3  # over the FP32 bar, inside this check
    assert _judge(tmp_path, _rows(), near, 'pose') == 1
    assert _judge(tmp_path, _rows(), near, 'pose', '--precision', 'fp16') == 0
    far = _rows()
    far[0, 0, 4] -= 0.05
    assert _judge(tmp_path, _rows(), far, 'pose', '--precision', 'fp16') == 1
    lost = _rows()
    lost[1, 0] = 0  # a row of score 0.9
    assert _judge(tmp_path, _rows(), lost, 'pose', '--precision', 'fp16') == 1


def test_an_fp16_classifier_is_judged_by_its_own_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_fp16_checks(monkeypatch, [_check('classify', 'top1_identical_share', '>=', 0.99)])
    near = _probabilities()
    near[0, 1] += 5e-3
    assert _judge(tmp_path, _probabilities(), near, 'classify', '--precision', 'fp16') == 0
    other = _probabilities()[:, ::-1].copy()
    assert _judge(tmp_path, _probabilities(), other, 'classify', '--precision', 'fp16') == 1


def test_a_classifiers_input_is_the_centre_of_the_shortest_edge(tmp_path: Path) -> None:
    from PIL import Image

    photo = np.zeros((100, 200, 3), dtype=np.uint8)
    photo[:, :50] = (255, 0, 0)
    photo[:, 50:150] = (0, 255, 0)  # what the centre square of the shortest edge holds
    photo[:, 150:] = (0, 0, 255)
    Image.fromarray(photo).save(tmp_path / 'a.png')
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps([{'file_name': 'a.png'}]))
    args = ['centre_crop', '--out', str(tmp_path), '--coco', str(tmp_path), '--pin', str(pin)]
    assert real_inputs.main([*args, '--side', '32']) == 0
    planes = real_oracle.read_planes(tmp_path / 'centre_crop32')
    assert planes.shape == (1, 3, 32, 32)
    middle = planes[0, :, :, 3:29]  # the resampling filter mixes the three columns at each edge
    assert (middle[0] == 0).all()
    assert (middle[1] == 255).all()
    assert (middle[2] == 0).all()


def test_each_task_row_judges_its_fp16_run_and_makes_its_own_input_size() -> None:
    table = run_real.load_table()
    rows = {row['name']: row for row in table['model']}
    tasks = {
        'yolo26s-pose': 'pose',
        'yolo26s-segment': 'segment',
        'yolo26s-obb': 'obb',
        'yolo26s-cls': 'classify',
    }
    for name, task in tasks.items():
        assert rows[name]['env']['OP_REAL_FP16'] == '1', name
        for judge, precision in zip(rows[name]['judges'], ('fp32', 'fp16'), strict=True):
            args = real_compare.build_parser().parse_args(judge[2:])
            assert (args.task, args.precision) == (task, precision), name
            assert args.prefix == f'{{out}}.{precision}', name
    for name, size in (('yolo26s-obb', '1024'), ('yolo26s-cls', '224')):
        assert rows[name]['env']['OP_REAL_HW'] == f'{size}x{size}'
        spec = table['input'][rows[name]['input']]
        assert any(size in arg for arg in spec['args']), name


def test_the_committed_fp16_bars_are_the_precision_profiles() -> None:
    """Where each bar of ``fp16_checks`` comes from, in the ``precision`` profile of parity_gates.json: no unmatched
    row of score 0.5 or more (P-box-confident), the share of images with every row matched (P-box), the score or
    probability delta of 0.02 and the matched IoU of 0.95 (P-box's note), and the same best class (P-label).

    Two near-equal boxes of one object trade score at half precision, in PyTorch's own FP16 too: 23 of 2,819 masked
    objects of 500 COCO photos and 7 of 1,322 oriented ones moved by more than 0.02, the worst by 0.10. So those two
    tasks hold the delta for the share of rows P-box holds it for, and the worst row to PyTorch's worst."""
    precision = {check['id']: check for check in load_profile(name='precision')['checks']}
    assert 'IoU >= 0.95 and confidence delta <= 0.02' in precision['P-box']['note']
    delta, iou = 0.02, 0.95
    assert delta == real_compare.SCORE_DELTA
    share = precision['P-box']['value']
    rows = {
        ('fp16.unmatched_confident', '<=', precision['P-box-confident']['value']),
        ('fp16.min_iou', '>=', iou),
        ('fp16.images_all_matched_share', '>=', share),
    }
    every = rows | {('fp16.score_max_abs', '<=', delta)}
    most = rows | {('fp16.score_close_share', '>=', share), ('fp16.score_max_abs', '<=', 0.1)}
    classes = {
        ('fp16.top1_identical_share', '>=', precision['P-label']['value']),
        ('fp16.prob_max_abs', '<=', delta),
    }
    checks = load_profile()['fp16_checks']
    got: dict[str, set[tuple[str, str, float]]] = {}
    for check in checks:
        got.setdefault(check['family'], set()).add((check['metric'], check['op'], check['value']))
    assert got == {'pose': every, 'segment': most, 'obb': most, 'classify': classes}
    assert len({check['id'] for check in checks}) == len(checks)


@pytest.mark.parametrize(
    ('task', 'make', 'at'),
    [
        ('pose', _rows, (0, 0, 4)),
        ('segment', _rows, (0, 0, 4)),
        ('obb', _oriented, (0, 0, 4)),
        ('classify', _probabilities, (0, 1)),
    ],
)
def test_an_fp16_run_is_judged_by_the_committed_bars(
    tmp_path: Path, task: str, make: Callable[[], np.ndarray], at: tuple[int, ...]
) -> None:
    ref = make()
    assert _judge(tmp_path, ref, ref.copy(), task, '--precision', 'fp16') == 0
    far = ref.copy()
    far[at] -= 0.03  # past the delta of 0.02, the rows and the best class unchanged
    assert _judge(tmp_path, ref, far, task, '--precision', 'fp16') == 1


def _many_rows(moved: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """100 objects of one image apart from each other, and a run in which the named ones moved their score."""
    rows = np.zeros((1, real_compare.MAX_ROWS, 6), dtype=np.float32)
    for i in range(100):
        x, y = 60.0 * (i % 10), 60.0 * (i // 10)
        rows[0, i] = (x, y, x + 40, y + 40, 0.6, 1)
    got = rows.copy()
    for i, by in moved.items():
        got[0, i, 4] += by
    return rows, got


@pytest.mark.parametrize(
    ('moved', 'verdict'),
    [
        ({3: 0.05, 40: -0.09}, 0),  # two of a hundred: the share P-box allows
        ({3: 0.05, 40: -0.05, 41: 0.03}, 1),  # three
        ({3: 0.12}, 1),  # one, further than PyTorch's own FP16 goes
    ],
)
def test_few_objects_of_a_segment_run_may_move_their_score_and_none_far(
    tmp_path: Path, moved: dict[int, float], verdict: int
) -> None:
    ref, got = _many_rows(moved)
    assert _judge(tmp_path, ref, got, 'segment', '--precision', 'fp16') == verdict


def _segment_run(tmp_path: Path, got_masks: np.ndarray | None) -> int:
    """An FP16 segment run with the reference's rows; ``got_masks``: the masks it wrote, else no masks file."""
    ref = _rows(1)
    masks = np.zeros((1, real_compare.MASKS, 8, 8), dtype=np.uint8)
    masks[0, 0, :4] = 1
    save_npz(tmp_path / 'ref.npz', {'rows': ref, 'masks': masks})
    prefix = _write(tmp_path, ref)
    if got_masks is not None:
        got_masks.tofile(f'{prefix}.masks.u8')
    args = ['yolo', '--ref', str(tmp_path / 'ref.npz'), '--prefix', prefix, '--task', 'segment']
    return real_compare.main([*args, '--precision', 'fp16'])


def test_an_fp16_segment_run_reports_its_mask_figures_as_having_no_bar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lost = np.zeros((1, real_compare.MASKS, 8, 8), dtype=np.uint8)
    lost[0, 0, :3] = 1  # one row of four of the mask lost
    assert _segment_run(tmp_path, lost) == 0  # no bar, so no verdict on the masks
    out = capsys.readouterr().out
    assert 'fp16.mask_iou_min: no bar (0.75, measured, not judged)' in out
    assert 'fp16.mask_pixels_differing_max: no bar (0.125, measured, not judged)' in out


def test_masks_that_were_never_written_are_not_reported_as_equal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _segment_run(tmp_path, None) == 0
    out = capsys.readouterr().out
    assert 'fp16.mask_iou_min: no bar (not measured in this run)' in out
    assert 's0.25.mask_iou_min' not in out
