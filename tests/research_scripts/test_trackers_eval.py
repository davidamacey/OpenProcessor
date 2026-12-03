"""Pure helpers of run RV6 (scripts/research/video/trackers_eval.py): purity, identity metrics, rules."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.research.video import trackers_eval as te


if TYPE_CHECKING:
    from pathlib import Path


def test_a_track_holding_two_letters_fails_the_purity_bar() -> None:
    boxes = [(1, 'A')] * 9 + [(1, 'B')] * 1 + [(2, 'B')] * 10
    got = te.track_purity(boxes)
    assert got.overall == pytest.approx(19 / 20)
    assert got.overall < te.BARS['purity']
    assert got.impure_tracks == 1


def test_purity_reports_the_minimum_over_tracks() -> None:
    boxes = [(1, 'A')] * 3 + [(1, 'B')] + [(2, 'C')] * 6
    got = te.track_purity(boxes)
    assert got.minimum == pytest.approx(0.75)
    assert got.overall == pytest.approx(9 / 10)


def test_unlettered_boxes_stay_out_of_purity() -> None:
    got = te.track_purity([(1, 'A'), (1, None), (1, 'A')])
    assert got.overall == 1.0
    assert got.n_lettered == 2


def test_an_iou_of_049_never_pairs_and_one_of_050_does() -> None:
    gt = [(0.0, 0.0, 1.0, 1.0)]
    # a box covering 0.49 of the unit square (intersection over union is 0.49)
    near = [(0.0, 0.0, 0.49, 1.0)]
    assert te.iou_distance(gt, near)[0][0] != te.iou_distance(gt, near)[0][0]  # NaN
    just = [(0.0, 0.0, 0.5, 1.0)]
    assert te.iou_distance(gt, just)[0][0] == pytest.approx(0.5)


def test_a_frame_without_truth_or_hypotheses_is_still_passed_to_update() -> None:
    frames = [
        te.JudgedFrame(
            clip='c', t_s=0.0, truth={'A': (0.1, 0.1, 0.5, 0.5)}, hyps={7: (0.1, 0.1, 0.5, 0.5)}
        ),
        te.JudgedFrame(clip='c', t_s=2.0, truth={}, hyps={}),
        te.JudgedFrame(clip='c', t_s=4.0, truth={}, hyps={9: (0.6, 0.6, 0.9, 0.9)}),
    ]
    acc = te.accumulate_clip(frames)
    # auto_id numbers the third frame 2 only if the empty second frame went through update()
    assert sorted(acc.mot_events.index.get_level_values(0).unique()) == [0, 2]
    scores = te.identity_scores([acc])
    assert scores['num_false_positives'] == 1
    assert scores['idr'] == pytest.approx(1.0)


def test_int8_rule_returns_fp16_when_recall_drops_0011_or_speedup_is_119() -> None:
    assert te.precision_rule(recall_fp16=0.800, recall_int8=0.789, speedup=1.5) == 'fp16'
    assert te.precision_rule(recall_fp16=0.800, recall_int8=0.795, speedup=1.19) == 'fp16'
    assert te.precision_rule(recall_fp16=0.800, recall_int8=0.795, speedup=1.20) == 'int8'
    assert te.precision_rule(recall_fp16=0.800, recall_int8=0.790, speedup=1.30) == 'int8'


def test_int8_rule_without_a_timing_stays_fp16() -> None:
    assert te.precision_rule(recall_fp16=0.8, recall_int8=0.8, speedup=None) == 'fp16'


def test_path_f_replaces_p_only_when_p_misses_more_than_005_and_f_keeps_the_bars() -> None:
    assert te.face_path_rule(recall_p=0.90, recall_f=0.96, f_keeps_bars=True) == 'F'
    assert te.face_path_rule(recall_p=0.91, recall_f=0.96, f_keeps_bars=True) == 'P'
    assert te.face_path_rule(recall_p=0.80, recall_f=0.96, f_keeps_bars=False) == 'P'


def test_appearance_is_covered_with_half_its_face_frames_and_counts_its_tracks() -> None:
    stats = te.appearance_stats(
        {
            ('c', 'A'): [5, 5, None, None],  # exactly half covered, one track
            ('c', 'B'): [3, 4, 3, 4],  # fully covered by two tracks
            ('c', 'C'): [None, None, None],  # not covered
        }
    )
    assert stats.n_appearances == 3
    assert stats.n_covered == 2
    assert stats.coverage == pytest.approx(2 / 3)
    assert stats.tracks_mean == pytest.approx(1.5)
    assert stats.share_over_limit == pytest.approx(0.0)


def _frame(objs: list[list[float]]) -> dict[str, object]:
    return {'s': 0, 'pts': 2.0, 'w': 100, 'h': 50, 'o': objs}


def test_a_path_p_face_carries_its_persons_track_and_a_path_f_face_its_own() -> None:
    face = [2, 11, 7, te.FACE_CLASS, 10, 5, 30, 25, 0.9, 0.0]
    person = [1, 7, -1, 0, 0, 0, 60, 50, 0.8, 0.0]
    assert te.face_boxes(_frame([person, face]), 'P') == {7: (0.1, 0.1, 0.3, 0.5)}
    assert te.face_boxes(_frame([person, face]), 'F') == {11: (0.1, 0.1, 0.3, 0.5)}


def test_a_face_without_a_track_is_not_scored() -> None:
    face = [2, -1, -1, te.FACE_CLASS, 10, 5, 30, 25, 0.9, 0.0]
    assert te.face_boxes(_frame([face]), 'F') == {}


def test_nearest_frame_is_within_one_frame_or_none() -> None:
    frames = [{'pts': 1.9667}, {'pts': 2.0}, {'pts': 2.0333}]
    assert te.nearest_frame(frames, 2.0) == {'pts': 2.0}
    assert te.nearest_frame(frames, 2.5) is None


def test_a_box_takes_the_letter_it_overlaps_best_and_none_below_the_bar() -> None:
    judged = {'A': (0.0, 0.0, 0.5, 0.5), 'B': (0.5, 0.5, 1.0, 1.0)}
    got = te.take_letters({1: (0.02, 0.0, 0.5, 0.5), 2: (0.7, 0.0, 1.0, 0.2)}, judged)
    assert got == {1: 'A', 2: None}


def test_rank_puts_the_purity_bar_first_then_identity_recall_then_cost() -> None:
    arms = [
        {'n': 'fast_impure', 'purity': 0.97, 'idr': 0.99, 'cost_per_s': 5.0},
        {'n': 'pure_low_idr', 'purity': 0.995, 'idr': 0.70, 'cost_per_s': 5.0},
        {'n': 'pure_high_idr_costly', 'purity': 0.995, 'idr': 0.80, 'cost_per_s': 30.0},
        {'n': 'pure_high_idr_cheap', 'purity': 0.995, 'idr': 0.80, 'cost_per_s': 12.0},
    ]
    assert [a['n'] for a in sorted(arms, key=te.rank_key)] == [
        'pure_high_idr_cheap',
        'pure_high_idr_costly',
        'pure_low_idr',
        'fast_impure',
    ]


def _write_arm(tmp_path: Path, hyp_track: dict[float, int]) -> tuple[Path, Path, Path, Path]:
    """One clip judged at 0 s, 2 s and 4 s with person A in the first two, and an arm that follows ``hyp_track``."""
    truth_dir = tmp_path / 'truth'
    truth_dir.mkdir()
    frames = [
        {'t_s': 0.0, 'people': ['A']},
        {'t_s': 2.0, 'people': ['A']},
        {'t_s': 4.0, 'people': []},
    ]
    (truth_dir / 'c1.json').write_text(json.dumps({'frames': frames}))
    letters = tmp_path / 'letters.json'
    box = [0.1, 0.1, 0.3, 0.4]
    faces = [
        {'clip': 'c1', 't_s': 0.0, 'box': box, 'letter': 'A'},
        {'clip': 'c1', 't_s': 2.0, 'box': box, 'letter': 'A'},
        {'clip': 'c1', 't_s': 4.0, 'box': [0.6, 0.6, 0.8, 0.9], 'letter': 'none'},
    ]
    letters.write_text(json.dumps({'schema': 1, 'faces': faces}))
    dump = tmp_path / 'dump.jsonl'
    rows = []
    for t, track in hyp_track.items():
        face = [te.FACES_GIE, track, -1, te.FACE_CLASS, 100, 50, 300, 200, 0.9, 0.5]
        rows.append({'s': 0, 'pts': t, 'w': 1000, 'h': 500, 'o': [face]})
    dump.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    result = tmp_path / 'result.jsonl'
    result.write_text(
        json.dumps({'type': 'file', 'index': 0, 'path': '/x/c1.mp4'}) + '\n'
        + json.dumps({'type': 'run', 'face_path': 'F', 'interval': 1, 'media_s': 6.0, 'tracker': 't'}) + '\n'
    )  # fmt: skip
    return dump, result, letters, truth_dir


def test_a_clean_arm_is_pure_covers_the_appearance_and_costs_a_count(tmp_path: Path) -> None:
    dump, result, letters, truth = _write_arm(tmp_path, {0.0: 5, 2.0: 5, 4.0: 5})
    arm = te.score_arm(dump, result, letters, truth).as_json()
    assert arm['purity'] == 1.0
    assert arm['coverage'] == 1.0
    assert arm['tracks_per_appearance'] == 1.0
    assert arm['face_recall'] == 1.0
    assert arm['num_false_positives'] == 1  # the face on the frame nobody was judged in
    assert arm['cost_per_s'] == pytest.approx(3 / 2 / 6.0 * 2)
    assert arm['keeps_bars'] is True


def test_an_arm_that_splits_a_person_over_two_tracks_counts_two_tracks_per_appearance(
    tmp_path: Path,
) -> None:
    dump, result, letters, truth = _write_arm(tmp_path, {0.0: 5, 2.0: 6, 4.0: 6})
    arm = te.score_arm(dump, result, letters, truth).as_json()
    assert arm['purity'] == 1.0
    assert arm['tracks_per_appearance'] == 2.0
    assert arm['num_switches'] == 1
