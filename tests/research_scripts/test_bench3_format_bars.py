"""format_bars: each bar F1 to F7, F9 and F10 of plan 08 section 5.3 fails on its own planted difference."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from PIL import Image

from scripts.research.bench3 import format_bars as fb


if TYPE_CHECKING:
    from pathlib import Path


EMB = [1.0, 0.0, 0.0, 0.0]
EMB_COS_998 = [0.998, (1 - 0.998**2) ** 0.5, 0.0, 0.0]


def _png(path: Path, array: np.ndarray) -> str:
    Image.fromarray(np.round(array).astype(np.uint8)).save(path)
    return path.name


@pytest.fixture
def previews(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    _png(tmp_path / 'base.png', rng.integers(0, 256, (64, 96, 3)))
    return tmp_path


def _side(*, raw: bool = False) -> dict[str, Any]:
    side: dict[str, Any] = {
        'file': 'scene.jpg',
        'l1': {
            'ok': True,
            'width': 96,
            'height': 64,
            'detections': [
                {'class': 'person', 'box': [0.1, 0.1, 0.5, 0.9], 'score': 0.9},
                {'class': 'car', 'box': [0.6, 0.5, 0.9, 0.9], 'score': 0.7},
            ],
            'faces': [{'box': [0.2, 0.1, 0.3, 0.25], 'score': 0.9, 'embedding': EMB}],
            'embedding': EMB,
            'ocr': ['STOP', 'EXIT'],
        },
        'l2': {
            'ok': True,
            'width': 96,
            'height': 64,
            'signals': {'sharpness': {'value': 100.0}, 'kind': {'value': 'sharp'}},
            'preview': {'width': 96, 'height': 64, 'file': 'base.png'},
        },
    }
    if raw:
        side['hybrid'] = {
            'path': 'preview',
            'reason': 'served',
            'route': 'host_jpeg',
            'developed_size': [96, 64],
        }
        side['full'] = {'long_side': 96, 'decodes_first': 1, 'decodes_repeat': 0}
    return side


def _row(*, raw: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = {'file': 'scene.jpg', 'format': 'CR2' if raw else 'JPEG'}
    if raw:
        row |= {'expected_path': 'preview', 'expected_reason': 'served', 'developed_size': [96, 64]}
    return row


def _compare(b: dict[str, Any], c: dict[str, Any], previews: Path, *, raw: bool = False):
    return fb.compare_file(_row(raw=raw), b, c, previews, previews)


def _failed(result: dict[str, Any]) -> set[str]:
    return {k for k, v in result['bars'].items() if not v['pass']}


def test_identical_outputs_pass_every_bar(previews: Path) -> None:
    result = _compare(_side(), _side(), previews)
    assert result['passed'], result
    assert set(result['bars']) == {'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7'}


def test_f1_a_refused_decode_or_another_size_fails(previews: Path) -> None:
    c = _side()
    c['l1']['ok'] = False
    assert 'F1' in _failed(_compare(_side(), c, previews))
    c = _side()
    c['l1']['width'] = 95
    assert 'F1' in _failed(_compare(_side(), c, previews))


def test_f2_a_box_below_iou_09_fails(previews: Path) -> None:
    c = _side()
    c['l1']['detections'][0]['box'] = [0.1, 0.1, 0.5, 0.7]
    assert _failed(_compare(_side(), c, previews)) == {'F2'}


def test_f2_a_borderline_box_may_stay_unpaired(previews: Path) -> None:
    c = _side()
    c['l1']['detections'].append({'class': 'dog', 'box': [0.0, 0.0, 0.1, 0.1], 'score': 0.26})
    assert _compare(_side(), c, previews)['passed']


def test_f2_class_identity_is_the_name_not_the_index(previews: Path) -> None:
    b, c = _side(), _side()
    b['l1']['detections'][0]['class_id'] = 0
    c['l1']['detections'][0]['class_id'] = 7
    assert _compare(b, c, previews)['passed']
    c['l1']['detections'][0]['class'] = 'bus'
    assert 'F2' in _failed(_compare(b, c, previews))


def test_f3_a_missing_face_fails(previews: Path) -> None:
    c = _side()
    c['l1']['faces'] = []
    assert 'F3' in _failed(_compare(_side(), c, previews))


def test_f3_a_weak_face_below_055_is_not_counted(previews: Path) -> None:
    c = _side()
    c['l1']['faces'].append({'box': [0.7, 0.1, 0.8, 0.2], 'score': 0.4, 'embedding': EMB})
    assert _compare(_side(), c, previews)['passed']


def test_f3_cosine_0998_fails(previews: Path) -> None:
    c = _side()
    c['l1']['faces'][0]['embedding'] = EMB_COS_998
    assert _failed(_compare(_side(), c, previews)) == {'F3'}


def test_f4_frame_embedding_cosine_0998_fails(previews: Path) -> None:
    c = _side()
    c['l1']['embedding'] = EMB_COS_998
    assert _failed(_compare(_side(), c, previews)) == {'F4'}


def test_f5_one_ocr_line_changed_fails_and_order_does_not_matter(previews: Path) -> None:
    c = _side()
    c['l1']['ocr'] = ['EXIT', 'STOP']
    assert _compare(_side(), c, previews)['passed']
    c['l1']['ocr'] = ['STOP', 'EXlT']
    assert _failed(_compare(_side(), c, previews)) == {'F5'}


def test_f6_a_signal_off_by_two_percent_fails(previews: Path) -> None:
    c = _side()
    c['l2']['signals']['sharpness']['value'] = 102.0
    assert _failed(_compare(_side(), c, previews)) == {'F6'}
    c['l2']['signals']['sharpness']['value'] = 100.9
    assert _compare(_side(), c, previews)['passed']


def test_f6_a_text_signal_must_be_identical_and_the_keys_equal(previews: Path) -> None:
    c = _side()
    c['l2']['signals']['kind']['value'] = 'soft'
    assert _failed(_compare(_side(), c, previews)) == {'F6'}
    c = _side()
    del c['l2']['signals']['kind']
    assert _failed(_compare(_side(), c, previews)) == {'F6'}


def test_f6_a_small_value_is_compared_by_the_absolute_bar(previews: Path) -> None:
    b, c = _side(), _side()
    b['l2']['signals']['sharpness']['value'] = 0.50
    c['l2']['signals']['sharpness']['value'] = 0.509
    assert _compare(b, c, previews)['passed']


def test_f7_a_preview_at_39_db_fails_and_another_size_fails(previews: Path) -> None:
    base = np.asarray(Image.open(previews / 'base.png')).astype(float)
    # PSNR = 20 log10(255 / rmse): an error of rmse 255 / 10**(39/20) is 39 dB
    rmse = 255 / 10 ** (39 / 20)
    noisy = base + np.where(np.arange(base.size).reshape(base.shape) % 2, rmse, -rmse)
    c = _side()
    c['l2']['preview']['file'] = _png(previews / 'noisy.png', np.clip(noisy, 0, 255))
    result = _compare(_side(), c, previews)
    assert _failed(result) == {'F7'}
    assert 38 < result['bars']['F7']['psnr_db'] < 40
    c = _side()
    c['l2']['preview']['width'] = 48
    assert 'F7' in _failed(_compare(_side(), c, previews))


def test_f7_a_preview_at_41_db_passes(previews: Path) -> None:
    base = np.asarray(Image.open(previews / 'base.png')).astype(float)
    rmse = 255 / 10 ** (41 / 20)
    noisy = base + np.where(np.arange(base.size).reshape(base.shape) % 2, rmse, -rmse)
    c = _side()
    c['l2']['preview']['file'] = _png(previews / 'quiet.png', np.clip(np.round(noisy), 0, 255))
    assert _compare(_side(), c, previews)['passed']


def test_a_field_one_tag_lacks_is_dropped_and_named(previews: Path) -> None:
    b = _side()
    del b['l1']['faces'][0]['embedding']
    result = _compare(b, _side(), previews)
    assert result['passed']
    assert 'faces.embedding' in result['dropped']


def test_raw_preview_path_passes_when_every_hybrid_bar_holds(previews: Path) -> None:
    result = _compare(_side(raw=True), _side(raw=True), previews, raw=True)
    assert result['passed'], result
    assert {'F9', 'F10'} <= set(result['bars'])


def test_f9_unexpected_path_or_reason_fails(previews: Path) -> None:
    c = _side(raw=True)
    c['hybrid']['path'] = 'full'
    c['hybrid']['route'] = 'cpu_raw'
    assert 'F9' in _failed(_compare(_side(raw=True), c, previews, raw=True))
    c = _side(raw=True)
    c['hybrid']['reason'] = 'aspect_differs'
    assert 'F9' in _failed(_compare(_side(raw=True), c, previews, raw=True))


def test_f9_a_preview_path_photo_on_the_cpu_raw_route_fails(previews: Path) -> None:
    c = _side(raw=True)
    c['hybrid']['route'] = 'cpu_raw'
    assert 'F9' in _failed(_compare(_side(raw=True), c, previews, raw=True))


def test_f9_a_preview_path_photo_must_report_the_developed_size(previews: Path) -> None:
    c = _side(raw=True)
    c['l2']['width'] = 48
    result = _compare(_side(raw=True), c, previews, raw=True)
    assert 'F9' in _failed(result)


def test_f9_a_full_decode_photo_must_take_the_cpu_raw_route(previews: Path) -> None:
    row = _row(raw=True) | {'expected_path': 'full', 'expected_reason': 'preview_too_small'}
    c = _side(raw=True)
    c['hybrid'] |= {'path': 'full', 'reason': 'preview_too_small', 'route': 'host_jpeg'}
    c.pop('full')
    assert 'F9' in _failed(fb.compare_file(row, _side(), c, previews, previews))
    c['hybrid']['route'] = 'cpu_raw'
    assert fb.compare_file(row, _side(), c, previews, previews)['passed']


def test_f10_a_4416_px_answer_to_max_dim_8192_fails(previews: Path) -> None:
    row = _row(raw=True) | {'developed_size': [8192 * 2, 64]}
    b, c = _side(raw=True), _side(raw=True)
    c['hybrid']['developed_size'] = [8192 * 2, 64]
    c['l2']['width'] = 8192 * 2
    c['full'] = {'long_side': 4416, 'decodes_first': 1, 'decodes_repeat': 0}
    result = fb.compare_file(row, b, c, previews, previews)
    assert 'F10' in _failed(result)
    c['full']['long_side'] = 8192
    assert 'F10' not in _failed(fb.compare_file(row, b, c, previews, previews))


def test_f10_a_second_full_decode_on_the_repeat_fails(previews: Path) -> None:
    c = _side(raw=True)
    c['full']['decodes_repeat'] = 1
    assert _failed(_compare(_side(raw=True), c, previews, raw=True)) == {'F10'}
    c = _side(raw=True)
    c['full']['decodes_first'] = 2
    assert _failed(_compare(_side(raw=True), c, previews, raw=True)) == {'F10'}


def test_a_small_raw_serves_its_own_long_side_at_f10(previews: Path) -> None:
    c = _side(raw=True)
    c['full']['long_side'] = 100
    assert 'F10' in _failed(_compare(_side(raw=True), c, previews, raw=True))


def test_report_counts_passed_files_and_names_the_failed_rows(previews: Path) -> None:
    c = _side()
    c['l1']['ocr'] = ['STOP']
    other = copy.deepcopy(_side()) | {'file': 'second.jpg'}
    rows = [_row(), _row() | {'file': 'second.jpg'}]
    report = fb.build_report(
        rows,
        {'scene.jpg': _side(), 'second.jpg': other},
        {'scene.jpg': c, 'second.jpg': other},
        previews,
        previews,
    )
    assert report['value'] == 1
    assert report['unit'] == 'files'
    assert report['raw']['failed'] == [{'file': 'scene.jpg', 'bars': ['F5']}]
    assert report['raw']['bars']['F2']['iou_min'] == 0.9


def test_a_file_missing_from_one_stack_fails_by_name(previews: Path) -> None:
    report = fb.build_report([_row()], {'scene.jpg': _side()}, {}, previews, previews)
    assert report['value'] == 0
    assert report['raw']['failed'][0]['bars'] == ['present']


def test_informational_row_measures_the_preview_against_the_full_decode(previews: Path) -> None:
    c = _side(raw=True)
    c['l2'] = c['l2'] | {'objects': {'person': 1}, 'face_count': 0, 'ocr': ['STOP']}
    info = fb.preview_cost(c)
    assert info['face_count_equal'] is False
    assert info['ocr_identical'] is False
    assert info['objects_equal'] is False
    assert info['frame_embedding_cosine'] is None
