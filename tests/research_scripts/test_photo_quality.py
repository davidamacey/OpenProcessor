"""Run R5: tiers, splits, metrics, eyes and smile rules, phrase-pair score and judge-group rules on hand-built data."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from scripts.research.photo_quality import (
    eyes,
    eyes_refit as refit,
    judge_groups,
    prompt_pair,
    score,
    signals,
)
from scripts.research.photo_quality.score import ARMS, Photo


ARM = {a.name: a for a in ARMS}


def _loop_laplacian_variance(g: list[list[int]]) -> float:
    """The engine kernel written as loops: mirrored border without repeating the edge pixel."""
    h, w = len(g), len(g[0])

    def refl(i: int, n: int) -> int:
        if n == 1:
            return 0
        return -i if i < 0 else (2 * n - 2 - i if i >= n else i)

    vals = [
        g[y][refl(x - 1, w)]
        + g[y][refl(x + 1, w)]
        + g[refl(y - 1, h)][x]
        + g[refl(y + 1, h)][x]
        - 4 * g[y][x]
        for y in range(h)
        for x in range(w)
    ]
    n = len(vals)
    return (n * sum(v * v for v in vals) - sum(vals) ** 2) / (n * n)


def _order(photos: list[Photo], arm: score.Arm) -> list[int]:
    """Indices best to worst: the picker applied again to what is left."""
    left, order = list(range(len(photos))), []
    while left:
        i = left[score.pick([photos[j] for j in left], arm)]
        order.append(i)
        left.remove(i)
    return order


def test_laplacian_variance_matches_the_kernel_definition() -> None:
    grey = np.array([[0, 9, 0, 3], [4, 0, 8, 0], [0, 7, 0, 1]], dtype=np.int32)
    assert signals.laplacian_variance(grey) == pytest.approx(
        _loop_laplacian_variance(grey.tolist())
    )
    assert signals.laplacian_variance(np.full((5, 5), 77, dtype=np.int32)) == 0.0


def test_grey_uses_the_engine_weights() -> None:
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    # (255 * w + 16384) >> 15 with w = 9798, 19235, 3735
    assert signals.grey_bt601(rgb).tolist() == [[76, 150, 29]]


def test_exposure_rule() -> None:
    grey = np.array([[0, 0, 0, 128]], dtype=np.int32)  # 3 of 4 values at or below 5
    low, high = signals.exposure_shares(grey)
    assert (low, high) == (0.75, 0.0)
    assert signals.exposure_bad(low, high)
    assert not signals.exposure_bad(0.25, 0.25)


def test_sharpness_alone_picks_the_sharpest() -> None:
    group = [Photo('a', 10.0), Photo('b', 50.0), Photo('c', 30.0)]
    assert score.pick(group, ARM['S']) == 1
    assert _order(group, ARM['S']) == [1, 2, 0]


def test_flagged_utility_photo_ranks_lowest_even_when_sharpest() -> None:
    group = [
        Photo('shot', 100.0, utility=True),
        Photo('worse', 10.0),
        Photo('worst', 5.0),
        Photo('copy', 90.0, duplicate_loser=True),
    ]
    order = _order(group, ARM['T2'])
    assert order[:2] == [1, 2]
    assert set(order[2:]) == {0, 3}
    assert score.pick(group, ARM['T1']) == 1


def test_exposure_tier_demotes_a_bad_exposure_unless_all_are_bad() -> None:
    group = [Photo('burnt', 100.0, exposure_bad=True), Photo('ok', 40.0)]
    assert score.pick(group, ARM['T1']) == 1
    all_bad = [Photo('x', 100.0, exposure_bad=True), Photo('y', 40.0, exposure_bad=True)]
    assert score.pick(all_bad, ARM['T1']) == 0


def test_face_tier_acts_only_inside_the_sharpness_band() -> None:
    sharp = Photo('sharp', 100.0)
    faced = Photo('faced', 98.0, n_frontal=2, largest_face=0.3)
    assert score.pick([sharp, faced], ARM['T2'], tau=0.0) == 0
    assert score.pick([sharp, faced], ARM['T2'], tau=0.1) == 1  # log1p(100) - log1p(98) is 0.02
    blurry = Photo('blurry', 5.0, n_frontal=3, largest_face=0.5)
    assert score.pick([sharp, blurry], ARM['T2'], tau=0.1) == 0


def test_eyes_lead_the_face_tier_and_the_head_breaks_the_last_tie() -> None:
    open_eyes = Photo('open', 100.0, n_frontal=2, largest_face=0.2, n_closed=0, n_smiling=1)
    blink = Photo('blink', 100.5, n_frontal=2, largest_face=0.4, n_closed=1, n_smiling=2)
    assert score.pick([open_eyes, blink], ARM['T2'], tau=0.1) == 1  # larger face wins without eyes
    assert score.pick([open_eyes, blink], ARM['T2+E'], tau=0.1) == 0
    a, b = Photo('a', 100.0, aesthetic=4.0, pair=0.4), Photo('b', 99.0, aesthetic=6.0, pair=0.6)
    assert score.pick([a, b], ARM['T2'], tau=0.1) == 0
    assert score.pick([a, b], ARM['T2+H'], tau=0.1) == 1
    assert score.pick([a, b], ARM['T2+P'], tau=0.1) == 1


def test_split_is_by_group_id_and_repeatable() -> None:
    ids = [f'g{i:03d}' for i in range(40)]
    fit, held = score.split_ids(ids, 3)
    assert not set(fit) & set(held)
    assert sorted(fit + held) == ids
    assert (fit, held) == score.split_ids(list(reversed(ids)), 3)
    assert fit != score.split_ids(ids, 4)[0]


def test_pick_accuracy_on_a_hand_made_preference_list() -> None:
    groups = {
        'g1': [Photo('a', 9.0), Photo('b', 3.0), Photo('c', 1.0)],
        'g2': [Photo('a', 2.0), Photo('b', 8.0), Photo('c', 1.0)],
        'g3': [Photo('a', 5.0), Photo('b', 4.0)],
        'g4': [Photo('a', 1.0), Photo('b', 2.0)],
    }
    truth = {'g1': 0, 'g2': 1, 'g3': 1, 'g4': 1}  # the judge disagrees with sharpness on g3 only
    correct = score.correct_picks(groups, truth, sorted(groups), ARM['S'], 0.0)
    assert correct == [True, True, False, True]
    assert score.pick_accuracy(correct) == 0.75


def test_fit_tau_prefers_the_smaller_band_on_a_tie_and_the_better_band_otherwise() -> None:
    groups = {
        f'g{i}': [Photo('sharp', 100.0), Photo('faced', 98.0, n_frontal=1, largest_face=0.2)]
        for i in range(4)
    }
    truth = dict.fromkeys(groups, 1)
    assert score.fit_tau(groups, truth, sorted(groups), ARM['T2']) == 0.05
    truth_sharp = dict.fromkeys(groups, 0)
    assert score.fit_tau(groups, truth_sharp, sorted(groups), ARM['T2']) == 0.0


def test_wilson_bootstrap_and_the_bar() -> None:
    lo, hi = score.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)
    diff, blo, bhi = score.paired_bootstrap([0.0] * 20, [1.0] * 20, resamples=200)
    assert (diff, blo, bhi) == (1.0, 1.0, 1.0)
    gain, spread, passed = score.beats([0.50, 0.52, 0.48], [0.60, 0.62, 0.58])
    assert gain == pytest.approx(0.10)
    assert spread == pytest.approx(0.02)
    assert passed
    assert not score.beats([0.50, 0.60, 0.40], [0.52, 0.62, 0.42])[2]


def test_closed_and_smile_scores_from_blendshape_dictionaries() -> None:
    shapes = {
        'eyeBlinkLeft': 0.9,
        'eyeBlinkRight': 0.3,
        'mouthSmileLeft': 0.2,
        'mouthSmileRight': 0.6,
    }
    assert eyes.closed_score(shapes) == 0.3  # the lower of the two blinks
    assert eyes.smile_score(shapes) == pytest.approx(0.4)  # the mean of the two smiles


def test_closed_eyes_threshold_is_the_highest_recall_at_precision_090() -> None:
    # closed faces score 0.9 0.8 0.7 0.6 0.4; open faces score 0.5 0.3 0.2 0.1 0.05 0.04 0.03 0.02 0.01 0.0
    s = [0.9, 0.8, 0.7, 0.6, 0.4, 0.5, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0]
    y = [1, 1, 1, 1, 1] + [0] * 10
    # t=0.6: 4 of 4 predicted are closed (precision 1.0, recall 0.8); t=0.5 adds an open face
    # (4 of 5 = 0.8 < 0.90); t=0.4 gives 5 of 6 = 0.83 < 0.90
    assert eyes.fit_closed_threshold(s, y) == 0.6
    assert eyes.fit_closed_threshold([0.1, 0.9], [1, 0]) is None  # no threshold reaches 0.90


def test_halves_swap_and_faces_below_the_limits_are_left_out() -> None:
    a, b = eyes.halves(10, 0)
    assert sorted(a + b) == list(range(10))
    assert not set(a) & set(b)
    assert eyes.halves(10, 0) == (a, b)
    rows: list[dict[str, Any]] = [
        {'found': True, 'side_px': 80, 'yaw': 0.1},
        {'found': True, 'side_px': 63, 'yaw': 0.1},  # below 64 px
        {'found': True, 'side_px': 90, 'yaw': -0.5},  # over the yaw limit
        {'found': False},
    ]
    assert eyes.select_faces(rows) == [rows[0], rows[2]]
    assert eyes.select_faces(rows, max_abs_yaw=0.35) == [rows[0]]


def test_smile_threshold_has_the_best_accuracy() -> None:
    s, y = [0.05, 0.1, 0.3, 0.6, 0.7], [0, 0, 0, 1, 1]
    t = eyes.fit_smile_threshold(s, y)
    assert t == 0.6
    assert eyes.accuracy(s, y, t) == 1.0


def test_frontal_test_from_landmarks() -> None:
    pts = [(0.0, 0.0)] * 478
    pts[33], pts[263], pts[1] = (40.0, 50.0), (60.0, 50.0), (51.0, 60.0)  # iod 20, offset 1
    assert eyes.frontal(pts)
    pts[1] = (58.0, 60.0)  # offset 8 is more than 0.25 of 20
    assert not eyes.frontal(pts)


def test_face_summary_counts_only_frontal_faces_of_enough_pixels() -> None:
    faces = [
        {'side_px': 300, 'frontal': True, 'closed': 0.9, 'smile': 0.1, 'photo_short': 1000},
        {'side_px': 200, 'frontal': True, 'closed': 0.1, 'smile': 0.8, 'photo_short': 1000},
        {'side_px': 63, 'frontal': True, 'closed': 0.9, 'smile': 0.9, 'photo_short': 1000},
        {'side_px': 400, 'frontal': False, 'closed': 0.9, 'smile': 0.9, 'photo_short': 1000},
    ]
    got = signals.face_summary(faces, closed_cut=0.5, smile_cut=0.5)
    assert got == {'n_frontal': 2, 'largest_face': 0.3, 'n_closed': 1, 'n_smiling': 1}
    assert signals.face_summary([], closed_cut=None, smile_cut=None)['n_frontal'] == 0


def test_prompt_pair_score_is_a_softmax_and_a_mean() -> None:
    good = np.array([[1.0, 0.0], [1.0, 0.0]])
    bad = np.array([[0.0, 1.0], [0.0, 1.0]])
    near_good = np.array([[0.8, 0.6]])  # cosines 0.8 and 0.6
    per_pair = prompt_pair.pair_scores(near_good, good, bad, scale=10.0)
    assert per_pair[0, 0] == pytest.approx(1 / (1 + math.exp(10 * (0.6 - 0.8))))
    assert per_pair[0, 0] > 0.5
    near_bad = np.array([[0.6, 0.8]])
    assert prompt_pair.pair_scores(near_bad, good, bad, scale=10.0)[0, 0] < 0.5
    # one pair near its good phrase, the other exactly between: the mean is the average of the two
    pos2, neg2 = np.array([[1.0, 0.0], [1.0, 1.0]]), np.array([[0.0, 1.0], [0.0, 0.0001]])
    mixed = prompt_pair.pair_scores(near_good, pos2, neg2, scale=10.0)
    assert prompt_pair.photo_scores(near_good, pos2, neg2, scale=10.0)[0] == pytest.approx(
        mixed.mean()
    )
    assert prompt_pair.pair_scores(near_good, good, bad, scale=0.0)[0, 0] == 0.5


def test_pairs_are_registered_as_written() -> None:
    assert len(prompt_pair.PAIRS) == 5
    assert prompt_pair.PAIRS[0] == (
        'a beautiful photo',
        'an ugly photo',
    )


def test_judge_group_rules() -> None:
    assert judge_groups.cut_group(list('abcdefghij')) == list('abcdef')
    assert judge_groups.distinct([b'a', b'b', b'a', b'c']) == [0, 1, 3]
    assert judge_groups.parse_best_cell('```json\n{"best_cell": 3}\n```', 6) == 3
    assert judge_groups.parse_best_cell('{"best_cell": 7}', 6) is None
    assert judge_groups.parse_best_cell('no json', 6) is None
    assert judge_groups.draw_ids(10, 5) == judge_groups.draw_ids(10, 5)


def _manifest(order: list[int]) -> dict[str, object]:
    return {
        'cells': [{'cell': i + 1, 'item_id': f'{k:02d}', 'box_id': ''} for i, k in enumerate(order)]
    }


def test_truth_keeps_only_groups_where_both_passes_name_the_same_photo() -> None:
    manifests = {
        'g1a': _manifest([0, 1, 2]),
        'g1b': _manifest([2, 0, 1]),
        'g2a': _manifest([0, 1, 2]),
        'g2b': _manifest([1, 2, 0]),
        'g3a': _manifest([0, 1, 2]),
        'g3b': _manifest([0, 1, 2]),
    }
    verdicts = {
        'g1a': '{"best_cell": 2}',
        'g1b': '{"best_cell": 3}',  # photo 1 in both passes
        'g2a': '{"best_cell": 1}',
        'g2b': '{"best_cell": 1}',  # photo 0, then photo 1
        'g3a': '{"best_cell": 1}',
        'g3b': None,  # no second verdict
    }
    truth, counts = judge_groups.agreed_truth(manifests, verdicts)
    assert truth == {'g1': 1}
    assert counts == {'groups': 3, 'answered_both': 2, 'agreed': 1}


def test_eye_aspect_ratio_is_lower_when_both_eyes_are_closed() -> None:
    def face(lid_gap: float) -> list[tuple[float, float]]:
        pts = [(0.0, 0.0)] * 468
        for corner, upper_a, upper_b, corner_b, lower_b, lower_a in eyes.EAR_EYES:
            pts[corner], pts[corner_b] = (0.0, 0.0), (10.0, 0.0)
            pts[upper_a], pts[upper_b] = (3.0, lid_gap), (7.0, lid_gap)
            pts[lower_a], pts[lower_b] = (3.0, -lid_gap), (7.0, -lid_gap)
        return pts

    assert eyes.eye_aspect_ratio(face(0.5)) == pytest.approx(-0.1)  # (1 + 1) / (2 * 10)
    assert eyes.eye_aspect_ratio(face(0.5)) > eyes.eye_aspect_ratio(
        face(2.0)
    )  # closed scores higher


def _refit_rows(*, overlap: bool) -> list[dict[str, Any]]:
    rng = np.random.default_rng(7)
    closed = rng.uniform(0.3 if overlap else 0.7, 1.0, 400)
    opened = rng.uniform(0.0, 0.8 if overlap else 0.5, 400)
    rows = [
        {'found': True, 'side_px': 100, 'closed': float(c), 'closed_label': 1} for c in closed
    ] + [{'found': True, 'side_px': 100, 'closed': float(o), 'closed_label': 0} for o in opened]
    return rows + [{'found': False, 'closed_label': 1}] * 4


def test_refit_passes_a_separable_set_in_all_ten_half_directions() -> None:
    out = refit.refit(_refit_rows(overlap=False))
    assert out['E0']['passing'] == 10
    assert len(out['E0']['directions']) == 10
    assert out['verdict'] == 'passes the R5 bar after a re-fit'
    assert out['not_found_share'] == pytest.approx(4 / 804)
    assert 0.5 <= out['E0']['full_cut'] <= 1.0


def test_refit_fits_at_precision_095_and_fails_an_overlapping_set() -> None:
    out = refit.refit(_refit_rows(overlap=True))
    for d in out['E0']['directions']:
        assert d['threshold'] is not None
    # a fit at 0.95 holds the fit-half precision at or above 0.95 on the fit half itself
    rows = eyes.select_faces(_refit_rows(overlap=True))
    s = np.asarray([r['closed'] for r in rows])
    y = np.asarray([r['closed_label'] for r in rows])
    assert eyes.precision_recall(s, y, float(out['E0']['full_cut']))[0] >= 0.95
    t90 = eyes.fit_closed_threshold(s.tolist(), y.tolist(), 0.90)
    assert t90 is not None
    assert eyes.precision_recall(s, y, t90)[0] < 0.95
    assert out['E0']['passing'] < 10
    assert out['verdict'] == 'fails the R5 bar after a re-fit'
