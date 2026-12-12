"""Offline tests of the OCR precision study's metrics and input rules (no GPU, no dataset)."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.bench import _ocr_precision_metrics as m, ocr_precision_accuracy as acc


if TYPE_CHECKING:
    from pathlib import Path


def det(box: list[float], score: float = 0.9) -> dict:
    return {'quad': m.box_quad(box), 'score': score}


def test_normalised_is_case_and_punctuation_blind() -> None:
    assert m.normalised('Co-Ca, Cola!') == m.normalised('COCACOLA') == 'cocacola'


def test_levenshtein_and_corpus_cer() -> None:
    assert m.levenshtein('kitten', 'sitting') == 3
    rec = m.recognition(['Stop', 'exlt'], ['STOP!', 'exit'])
    assert rec['correct'] == [True, False]
    assert rec['word_acc'] == 0.5
    assert rec['cer'] == pytest.approx(1 / 8)  # one edit over 4 + 4 reference characters


def test_a_detection_needs_half_overlap_and_a_region_is_matched_once() -> None:
    gt = [m.box_quad([0, 0, 10, 10])]
    exact, shifted = det([0, 0, 10, 10], 0.9), det([6, 0, 16, 10], 0.8)
    assert m.quad_iou(exact['quad'], gt[0]) == pytest.approx(1.0)
    assert m.quad_iou(shifted['quad'], gt[0]) == pytest.approx(4 / 16)
    one = m.match_detections([exact, exact], gt, [])
    assert one['matched'] == {0: 0}
    assert m.match_detections([shifted], gt, [])['matched'] == {}


def test_a_detection_on_a_do_not_care_region_is_left_uncounted() -> None:
    dont = [m.box_quad([20, 0, 30, 10])]
    found = m.match_detections([det([20, 0, 30, 10]), det([50, 50, 60, 60])], [], dont)
    assert found['ignored'] == {0}
    assert m.prf(0, 2 - len(found['ignored']), 0)['precision'] == 0.0


def test_prf_is_the_harmonic_mean() -> None:
    score = m.prf(6, 8, 12)
    assert score['precision'] == 0.75
    assert score['recall'] == 0.5
    assert score['hmean'] == pytest.approx(0.6)


def test_a_word_is_read_when_a_covering_detection_has_it_as_a_token() -> None:
    dets = [det([0, 0, 100, 10])]
    assert m.word_read([5, 0, 25, 10], 'Stop', dets, ['main STOP. street'])
    assert not m.word_read([5, 0, 25, 10], 'Stop', dets, ['main sto street'])
    assert not m.word_read([200, 0, 220, 10], 'Stop', dets, ['stop'])


def test_the_bar_is_a_ratio_and_an_error_rate_is_compared_by_its_own_change() -> None:
    assert m.meets_bar(m.ratio_to(0.90, 0.892))
    assert not m.meets_bar(m.ratio_to(0.90, 0.88))
    assert m.ratio_to(0.05, 0.05, lower_is_better=True) == 1.0
    assert m.meets_bar(m.ratio_to(0.0112, 0.0113, lower_is_better=True))
    assert not m.meets_bar(m.ratio_to(0.01, 0.012, lower_is_better=True))


def test_paired_bootstrap_counts_flips_and_brackets_the_difference() -> None:
    a = [True] * 90 + [False] * 10
    b = [True] * 88 + [False] * 12
    result = m.paired_bootstrap(a, b)
    assert (result['lost'], result['gained']) == (2, 0)
    assert result['diff'] == pytest.approx(-0.02)
    assert result['low'] <= result['diff'] <= result['high']


def test_the_detector_input_follows_the_live_plan() -> None:
    assert acc.det_size(480, 640) == (736, 992)
    assert acc.det_size(3000, 4000) == (
        1440,
        1920,
    )  # no raise past 736, then the longer side capped
    assert acc.det_size(2000, 800) == (1920, 768)
    assert acc.det_size(100, 3000) == (
        64,
        1920,
    )  # raised to 736 high, then the width capped and the height scaled with it


def test_ctc_collapse_skips_blank_and_repeats() -> None:
    classes = ['blank', 'a', 'b', ' ']
    assert acc.ctc_text(classes, np.array([0, 1, 1, 0, 1, 2, 2, 0, 9])) == 'aab'


def test_two_recogniser_runs_are_compared_line_by_line(tmp_path: Path) -> None:
    dictionary = tmp_path / 'dict.txt'
    dictionary.write_text('a\nb\n')  # classes: blank, a, b, space
    (tmp_path / 'manifest.json').write_text(
        json.dumps(
            {
                'kind': 'rec',
                'items': [{'file': 'x.u8', 'h': 48, 'w': 320, 'n': 2, 'ids': ['p', 'q']}],
            }
        )
    )
    for run, rows in (('a', [[1, 2, 0], [1, 0, 2]]), ('b', [[1, 2, 0], [2, 0, 2]])):
        out = tmp_path / run
        out.mkdir()
        np.asarray(rows, np.int32).tofile(out / 'x.u8.idx.i32')
    args = argparse.Namespace(
        set=tmp_path, a=tmp_path / 'a', b=tmp_path / 'b', dictionary=dictionary
    )
    result = acc.rec_agreement(args)
    assert result['identical'] == 0.5
    assert result['examples'] == [('q', 'ab', 'bb')]
