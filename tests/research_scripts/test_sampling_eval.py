"""Pure helpers of run RV2 (scripts/research/video/sampling_eval.py): arms, ranking, moment metrics."""

from __future__ import annotations

import pytest

from scripts.research.video import sampling_eval as se


def test_uniform_arms_are_subsets_of_the_4_fps_grid() -> None:
    assert se.uniform_frames(20, 0.5) == set(range(0, 20, 2))
    assert se.uniform_frames(20, 1.0) == {0, 4, 8, 12, 16}
    assert se.uniform_frames(20, 4.0) == {0, 16}
    assert se.uniform_frames(5, 0.25) == {0, 1, 2, 3, 4}


def test_cap_widens_the_interval_of_a_long_video_only() -> None:
    assert se.capped_uniform_frames(400, 100.0, 2.0, 100) == se.uniform_frames(400, 2.0)
    capped = se.capped_uniform_frames(4000, 1000.0, 2.0, 100)  # 10 s step
    assert len(capped) == 100
    assert sorted(capped)[:3] == [0, 40, 80]


def test_keyframes_snap_to_the_nearest_frame_and_stay_inside_the_clip() -> None:
    assert se.keyframe_frames([0.0, 2.1, 9.9], 20) == {0, 8, 19}
    assert se.keyframe_frames([], 0) == set()


def test_shots_give_their_middle_frame_plus_uniform_4_s() -> None:
    frames = se.shot_frames([(0.0, 3.0), (3.0, 11.0)], 48, 4.0)
    assert {6, 28} <= frames
    assert {0, 16, 32} <= frames


def test_scene_arm_adds_a_frame_only_where_the_next_sample_differs() -> None:
    n = 24  # samples at 0, 8, 16
    rows = {0: {8: 0.95}, 8: {8 + j: 0.5 for j in range(1, 9)} | {12: 0.5}}
    mid = se.scene_frames(n, rows, tau=0.2, mode='mid', bound={})
    assert mid == {0, 8, 16, 12}  # only the interval 8..16 changed
    still = dict.fromkeys(range(1, 9), 0.95)
    first = se.scene_frames(
        n, {0: still, 8: {9: 0.97, 10: 0.97, 11: 0.5, 16: 0.4}}, tau=0.2, mode='first', bound={}
    )
    assert first == {0, 8, 16, 11}


def test_scene_arm_counts_a_missing_score_as_unchanged_when_the_bound_is_high() -> None:
    assert se.scene_frames(24, {}, tau=0.2, mode='mid', bound={0: 0.95, 8: 0.95}) == {0, 8, 16}
    assert 4 in se.scene_frames(24, {}, tau=0.2, mode='mid', bound={0: 0.5, 8: 0.95})


def test_quantile_threshold_is_the_distance_the_top_share_exceeds() -> None:
    d = [i / 100 for i in range(100)]
    assert se.quantile_threshold(d, 0.10) == pytest.approx(0.89)
    assert sum(x > se.quantile_threshold(d, 0.10) for x in d) == 10


def test_best_per_video_keeps_only_arm_frames_and_the_best_of_each_video() -> None:
    hits = [('a', 3, 0.9), ('a', 4, 0.8), ('b', 0, 0.7), ('a', 8, 0.95)]
    arm = {'a': {4, 8}, 'b': {0}}
    assert se.best_per_video(hits, arm) == [('a', 8, 0.95), ('b', 0, 0.7)]
    assert se.best_per_video(hits, {'a': {4}}) == [('a', 4, 0.8)]


def test_a_moment_three_seconds_outside_a_span_is_not_correct() -> None:
    spans = {'a': [(10.0, 12.0)]}
    inside = se.judge_query(
        [('a', 4 * 13, 0.9)], spans
    )  # 13 s, 1 s after the span: inside the 2 s slack
    outside = se.judge_query([('a', 4 * 15, 0.9)], spans)  # 15 s, 3 s after
    assert inside['recall'] == 1.0
    assert outside['recall'] == 0.0
    assert outside['time_in_span'] == 0.0


def test_recall_divides_by_the_relevant_videos_capped_at_ten() -> None:
    spans = {f'v{i}': [(0.0, 2.0)] for i in range(40)}
    top = [(f'v{i}', 0, 1.0 - i / 100) for i in range(10)]
    assert se.judge_query(top, spans)['recall'] == 1.0
    two = {'v0': [(0.0, 2.0)], 'v1': [(0.0, 2.0)]}
    assert se.judge_query([('v0', 0, 0.9), ('x', 0, 0.8)], two)['recall'] == 0.5


def test_a_wrong_video_counts_against_precision_not_time_in_span() -> None:
    spans = {'a': [(0.0, 2.0)]}
    m = se.judge_query([('x', 0, 0.9), ('a', 0, 0.8)], spans)
    assert m['precision'] == 0.5
    assert m['time_in_span'] == 1.0


def test_span_coverage_is_the_share_of_spans_with_a_sampled_frame() -> None:
    spans = {'a': [(0.0, 2.0), (40.0, 42.0)]}
    assert se.span_coverage({'a': {0}}, spans) == 0.5
    assert se.span_coverage({'a': {0, 4 * 41}}, spans) == 1.0


def test_paired_bootstrap_interval_of_a_constant_gap_is_that_gap() -> None:
    lo, hi = se.paired_bootstrap([0.5] * 20, [0.3] * 20)
    assert lo == pytest.approx(0.2)
    assert hi == pytest.approx(0.2)


def test_parse_shots_reads_the_cli_json() -> None:
    assert se.parse_shots([{'start_time': '0.000', 'end_time': '33.600'}]) == [(0.0, 33.6)]


def test_poster_pick_takes_the_best_and_the_earliest_on_a_tie() -> None:
    assert se.poster_pick([0.2, 0.9, 0.9, 0.1]) == 1
    assert se.poster_pick([0.5]) == 0


def test_sign_test_is_exact_and_two_sided() -> None:
    assert se.sign_test_p(0, 0) == 1.0
    assert se.sign_test_p(10, 0) == pytest.approx(2 / 1024)
    assert se.sign_test_p(5, 5) == 1.0


def test_fill_missing_gives_a_duplicate_frame_the_score_of_the_frame_before_it() -> None:
    hits = [('a', 0, 0.5), ('a', 3, 0.7), ('b', 1, 0.2)]
    out = se.fill_missing(hits, {'a': {0, 3}, 'b': {1}}, {'a': 5, 'b': 2})
    assert {(c, k): s for c, k, s in out} == {
        ('a', 0): 0.5, ('a', 1): 0.5, ('a', 2): 0.5, ('a', 3): 0.7, ('a', 4): 0.7, ('b', 0): 0.2, ('b', 1): 0.2,
    }  # fmt: skip


def test_fill_missing_adds_nothing_when_the_source_frame_was_not_returned() -> None:
    out = se.fill_missing([('a', 0, 0.5)], {'a': {0, 2}}, {'a': 4})
    assert ('a', 3, 0.5) not in out
    assert ('a', 1, 0.5) in out


def test_uniform_arm_can_start_late_off_the_judged_grid() -> None:
    assert se.uniform_frames(40, 2.0, 1.0) == {4, 12, 20, 28, 36}
