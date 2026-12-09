"""The real-weights parity tools (``real_inputs``, ``real_oracle``, ``real_compare``): the matching, the
judging and the file formats a harness run depends on. CPU only, synthetic arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.native_parity import real_compare, real_inputs, real_oracle
from scripts.native_parity._common import save_npz


if TYPE_CHECKING:
    from pathlib import Path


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
