"""Pure helpers of run RV6 (scripts/research/video/trackers_eval.py): purity, identity metrics, rules."""

from __future__ import annotations

import gzip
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
    assert got.n_labelled == 2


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


def test_a_gzip_dump_loads_the_same_frames_as_a_plain_one(tmp_path: Path) -> None:
    rows = [
        {'s': 0, 'pts': 0.1, 'w': 10, 'h': 10, 'o': []},
        {'s': 0, 'pts': 0.0, 'w': 10, 'h': 10, 'o': []},
    ]
    text = '\n'.join(json.dumps(r) for r in rows) + '\n'
    plain = tmp_path / 'dump.jsonl'
    plain.write_text(text)
    packed = tmp_path / 'dump.jsonl.gz'
    packed.write_bytes(gzip.compress(text.encode()))
    assert te.load_dump(packed) == te.load_dump(plain)
    assert [f['pts'] for f in te.load_dump(packed)[0]] == [0.0, 0.1]


def test_a_box_takes_the_letter_it_overlaps_best_and_none_below_the_bar() -> None:
    judged = {'A': (0.0, 0.0, 0.5, 0.5), 'B': (0.5, 0.5, 1.0, 1.0)}
    got = te.take_identities({1: (0.02, 0.0, 0.5, 0.5), 2: (0.7, 0.0, 1.0, 0.2)}, judged)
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


def _truth_rows(
    clip: str, t: float, box: list[float], label: str, size_px: float = 80.0
) -> dict[str, object]:
    return {
        'clip': clip,
        't_s': t,
        'box': box,
        'size_px': size_px,
        'label': label,
        'identity': None,
        'scored': True,
    }


def _write_truth(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(json.dumps({'schema': 2, 'min_face_px': 40.0, 'faces': rows}))
    return path


def _write_arm(tmp_path: Path, hyp_track: dict[float, int]) -> tuple[Path, Path, Path, Path]:
    """One clip judged at 0 s, 2 s and 4 s with person P1 in the first two, and an arm that follows ``hyp_track``."""
    truth_dir = tmp_path / 'truth'
    truth_dir.mkdir(parents=True)
    frames = [
        {'t_s': 0.0, 'people': ['A']},
        {'t_s': 2.0, 'people': ['A']},
        {'t_s': 4.0, 'people': []},
    ]
    (truth_dir / 'c1.json').write_text(json.dumps({'frames': frames}))
    box = [0.1, 0.1, 0.3, 0.4]
    letters = _write_truth(
        tmp_path / 'truth_identities.json',
        [
            _truth_rows('c1', 0.0, box, 'P1'),
            _truth_rows('c1', 2.0, box, 'P1'),
            _truth_rows('c1', 4.0, [0.6, 0.6, 0.8, 0.9], 'not_face'),
        ],
    )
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


def _two_person_clip(names: tuple[str, str]) -> list[te.JudgedFrame]:
    """Two judged people; the second moment holds only the second one, and the arm tracks both without a slip."""
    first, second = names
    a, b = (0.1, 0.1, 0.3, 0.4), (0.5, 0.5, 0.8, 0.9)
    return [
        te.JudgedFrame('c', 0.0, {first: a, second: b}, {5: a, 6: b}),
        te.JudgedFrame('c', 2.0, {second: b}, {6: b}),
        te.JudgedFrame('c', 4.0, {first: a, second: b}, {5: a, 6: b}),
    ]


def test_identity_scores_do_not_depend_on_how_the_judges_numbered_the_people() -> None:
    plain = te.identity_scores([te.accumulate_clip(_two_person_clip(('P1', 'P2')))])
    swapped = te.identity_scores([te.accumulate_clip(_two_person_clip(('P2', 'P1')))])
    assert plain == swapped
    assert plain['idf1'] == pytest.approx(1.0)
    assert plain['num_switches'] == 0


def _write_two_person_arm(tmp_path: Path, names: tuple[str, str]) -> tuple[Path, Path, Path, Path]:
    """Two people at three judged moments (the middle one shows only the second); the arm tracks both cleanly."""
    truth_dir = tmp_path / 'truth'
    truth_dir.mkdir(parents=True)
    moments = [0.0, 2.0, 4.0]
    (truth_dir / 'c1.json').write_text(
        json.dumps({'frames': [{'t_s': t, 'people': []} for t in moments]})
    )
    first, second = names
    a, b = [0.1, 0.1, 0.3, 0.4], [0.5, 0.5, 0.8, 0.9]
    rows = []
    for t in moments:
        if t != 2.0:
            rows.append(_truth_rows('c1', t, a, first))
        rows.append(_truth_rows('c1', t, b, second))
    identities = _write_truth(tmp_path / 'identities.json', rows)
    dump = tmp_path / 'dump.jsonl'
    out = []
    for t in moments:
        objs = (
            [[te.FACES_GIE, 5, -1, te.FACE_CLASS, 100, 50, 300, 200, 0.9, 0.5]] if t != 2.0 else []
        )
        objs.append([te.FACES_GIE, 6, -1, te.FACE_CLASS, 500, 250, 800, 450, 0.9, 0.5])
        out.append({'s': 0, 'pts': t, 'w': 1000, 'h': 500, 'o': objs})
    dump.write_text('\n'.join(json.dumps(r) for r in out) + '\n')
    result = tmp_path / 'result.jsonl'
    result.write_text(
        json.dumps({'type': 'file', 'index': 0, 'path': '/x/c1.mp4'}) + '\n'
        + json.dumps({'type': 'run', 'face_path': 'F', 'interval': 1, 'media_s': 6.0, 'tracker': 't'}) + '\n'
    )  # fmt: skip
    return dump, result, identities, truth_dir


def test_a_whole_arm_scores_the_same_whatever_numbers_the_judges_gave_the_people(
    tmp_path: Path,
) -> None:
    plain = te.score_arm(*_write_two_person_arm(tmp_path / 'plain', ('P1', 'P2'))).as_json()
    swapped = te.score_arm(*_write_two_person_arm(tmp_path / 'swapped', ('P2', 'P1'))).as_json()
    assert plain == swapped
    assert plain['idf1'] == pytest.approx(1.0)
    assert plain['num_switches'] == 0
    assert plain['purity'] == 1.0


def _write_two_clip_arm(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Two clips, one pure face track each; the tracker numbers both tracks 5 and the judges name them P1 and P2."""
    truth_dir = tmp_path / 'truth'
    truth_dir.mkdir(parents=True)
    box = [0.1, 0.1, 0.3, 0.4]
    rows, dump_rows, result = [], [], []
    for index, (clip, name) in enumerate([('c1', 'P1'), ('c2', 'P2')]):
        (truth_dir / f'{clip}.json').write_text(
            json.dumps({'frames': [{'t_s': 0.0, 'people': []}]})
        )
        rows.append(_truth_rows(clip, 0.0, box, name))
        objs = [[te.FACES_GIE, 5, -1, te.FACE_CLASS, 100, 50, 300, 200, 0.9, 0.5]]
        dump_rows.append({'s': index, 'pts': 0.0, 'w': 1000, 'h': 500, 'o': objs})
        result.append(json.dumps({'type': 'file', 'index': index, 'path': f'/x/{clip}.mp4'}))
    identities = _write_truth(tmp_path / 'identities.json', rows)
    dump = tmp_path / 'dump.jsonl'
    dump.write_text('\n'.join(json.dumps(r) for r in dump_rows) + '\n')
    run = {'type': 'run', 'face_path': 'F', 'interval': 1, 'media_s': 2.0, 'tracker': 't'}
    out = tmp_path / 'result.jsonl'
    out.write_text('\n'.join([*result, json.dumps(run)]) + '\n')
    return dump, out, identities, truth_dir


def test_two_clips_that_reuse_a_track_number_keep_their_tracks_apart_in_purity(
    tmp_path: Path,
) -> None:
    purity = te.score_arm(*_write_two_clip_arm(tmp_path)).purity
    assert purity.n_tracks == 2
    assert purity.impure_tracks == 0
    assert purity.overall == 1.0


def _write_sized_arm(
    tmp_path: Path, sizes: list[float], labels: list[str]
) -> tuple[Path, Path, Path, Path]:
    """One moment with four faces, side by side, of the given sizes and labels; the arm reports all four."""
    truth_dir = tmp_path / 'truth'
    truth_dir.mkdir(parents=True)
    (truth_dir / 'c1.json').write_text(json.dumps({'frames': [{'t_s': 0.0, 'people': []}]}))
    boxes = [
        [0.0, 0.0, 0.2, 0.4],
        [0.25, 0.0, 0.45, 0.4],
        [0.5, 0.0, 0.7, 0.4],
        [0.75, 0.0, 0.95, 0.4],
    ]
    rows = [
        _truth_rows('c1', 0.0, b, lab, size)
        for b, lab, size in zip(boxes, labels, sizes, strict=True)
    ]
    identities = _write_truth(tmp_path / 'identities.json', rows)
    dump = tmp_path / 'dump.jsonl'
    objs = [
        [
            te.FACES_GIE,
            10 + i,
            -1,
            te.FACE_CLASS,
            b[0] * 1000,
            b[1] * 500,
            b[2] * 1000,
            b[3] * 500,
            0.9,
            0.5,
        ]
        for i, b in enumerate(boxes)
    ]
    dump.write_text(json.dumps({'s': 0, 'pts': 0.0, 'w': 1000, 'h': 500, 'o': objs}) + '\n')
    result = tmp_path / 'result.jsonl'
    result.write_text(
        json.dumps({'type': 'file', 'index': 0, 'path': '/x/c1.mp4'}) + '\n'
        + json.dumps({'type': 'run', 'face_path': 'F', 'interval': 1, 'media_s': 2.0, 'tracker': 't'}) + '\n'
    )  # fmt: skip
    return dump, result, identities, truth_dir


def test_only_faces_of_40_px_or_more_are_scored_and_the_rest_are_ignored(tmp_path: Path) -> None:
    # 40 px is scored, 39.9 px is an ignore region (its arm box is no false positive), `not_face` at 60 px is a
    # false positive, `too_small_or_blurred` at 60 px is an ignore region
    args = _write_sized_arm(
        tmp_path, [40.0, 39.9, 60.0, 60.0], ['P1', 'P2', 'not_face', 'too_small_or_blurred']
    )
    arm = te.score_arm(*args).as_json()
    assert arm['num_objects'] == 1
    assert arm['num_false_positives'] == 1
    assert arm['face_recall_n'] == 1
    assert arm['ignore_regions'] == 2


def test_the_arm_reports_the_share_of_each_class_above_and_below_40_px(tmp_path: Path) -> None:
    args = _write_sized_arm(
        tmp_path, [40.0, 39.9, 60.0, 20.0], ['P1', 'P2', 'not_face', 'too_small_or_blurred']
    )
    classes = te.score_arm(*args).as_json()['truth_classes']
    assert (classes['ge_min'], classes['lt_min']) == (2, 2)
    assert classes['identity'] == {
        'ge_min': 1,
        'lt_min': 1,
        'share_of_ge_min': 0.5,
        'share_of_lt_min': 0.5,
    }
    assert classes['not_face']['share_of_ge_min'] == 0.5
    assert classes['too_small_or_blurred']['share_of_lt_min'] == 0.5


def test_a_truth_file_of_another_schema_is_refused(tmp_path: Path) -> None:
    old = tmp_path / 'letters.json'
    old.write_text(json.dumps({'schema': 1, 'faces': []}))
    with pytest.raises(ValueError, match='schema'):
        te.read_truth(old)


# ---------------------------------------------------------------------------------------------- clock correction


def _clock_arm(tmp_path: Path, offset_frames: int) -> tuple[Path, Path, Path, Path]:
    """A 30 fps clip judged at 0 s and 2 s (P1 in both). The face is on container frames 0 and 58, the frames the
    judged moments show once two frame times of lead are taken off; the dump labels them ``offset_frames`` later."""
    truth_dir = tmp_path / 'truth'
    truth_dir.mkdir(parents=True)
    (truth_dir / 'c1.json').write_text(
        json.dumps({'frames': [{'t_s': 0.0, 'people': ['A']}, {'t_s': 2.0, 'people': ['A']}]})
    )
    box = [0.1, 0.1, 0.3, 0.4]
    letters = _write_truth(
        tmp_path / 'ids.json',
        [_truth_rows('c1', 0.0, box, 'P1'), _truth_rows('c1', 2.0, box, 'P1')],
    )
    rows = []
    for f in range(130):
        o = [[te.FACES_GIE, 5, -1, te.FACE_CLASS, 100, 50, 300, 200, 0.9]] if f in (0, 58) else []
        rows.append({'s': 0, 'pts': (f + offset_frames) / 30, 'w': 1000, 'h': 500, 'o': o})
    dump = tmp_path / 'dump.jsonl'
    dump.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    result = tmp_path / 'result.jsonl'
    result.write_text(
        json.dumps({'type': 'file', 'index': 0, 'path': '/x/c1.mp4'}) + '\n'
        + json.dumps({'type': 'run', 'face_path': 'F', 'interval': 1, 'media_s': 4.3, 'tracker': 't'}) + '\n'
    )  # fmt: skip
    return dump, result, letters, truth_dir


def test_a_container_clock_arm_misses_the_second_judged_face_until_the_truth_is_retimed(
    tmp_path: Path,
) -> None:
    dump, result, letters, truth = _clock_arm(tmp_path, 0)
    plain = te.score_arm(dump, result, letters, truth).as_json()
    fixed = te.score_arm(
        dump, result, letters, truth, te.MIN_FACE_PX, te.ClockCorrection(2)
    ).as_json()
    assert plain['face_recall'] == pytest.approx(0.5)
    assert fixed['face_recall'] == 1.0


def test_a_truth_clock_arm_loses_the_first_moment_until_its_times_move_back(tmp_path: Path) -> None:
    dump, result, letters, truth = _clock_arm(tmp_path, 2)
    plain = te.score_arm(dump, result, letters, truth).as_json()
    fixed = te.score_arm(
        dump, result, letters, truth, te.MIN_FACE_PX, te.ClockCorrection(2), arm_on_truth_clock=True
    ).as_json()
    assert plain['face_recall'] == pytest.approx(0.5)
    assert (
        plain['missing_frames'] == 1
    )  # the t=0 artifact: the first frame is labelled 2 frame times late
    assert fixed['face_recall'] == 1.0
    assert fixed['missing_frames'] == 0


def test_the_committed_correction_is_two_frames_for_every_clip() -> None:
    fix = te.ClockCorrection.load()
    assert fix.lag('any_clip') == 2


def test_a_per_clip_entry_overrides_the_default(tmp_path: Path) -> None:
    path = tmp_path / 'c.json'
    path.write_text(json.dumps({'schema': 1, 'truth_lag_frames': 2, 'clips': {'odd': 0}}))
    fix = te.ClockCorrection.load(path)
    assert (fix.lag('odd'), fix.lag('other')) == (0, 2)
    path.write_text(json.dumps({'schema': 9, 'truth_lag_frames': 2}))
    with pytest.raises(ValueError, match='schema'):
        te.ClockCorrection.load(path)
