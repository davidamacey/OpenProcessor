"""Face-miss attribution (scripts/research/video/face_misses.py) on a tiny synthetic dump."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.research.video import face_misses as fm, trackers_eval as te


if TYPE_CHECKING:
    from pathlib import Path

W, H = 1000, 500
TRUTH = (0.20, 0.20, 0.30, 0.40)  # 100 px wide, 100 px tall in the 1000x500 frame


def _face(box: tuple[float, float, float, float], track: int = -1, score: float = 0.8) -> list[Any]:
    x1, y1, x2, y2 = box
    return [2, track, -1, 80, x1 * W, y1 * H, x2 * W, y2 * H, score]


def _frames(per_frame: list[list[list[Any]]]) -> list[dict[str, Any]]:
    return [
        {'s': 0, 'pts': round(i / 30, 6), 'w': W, 'h': H, 'o': objects}
        for i, objects in enumerate(per_frame)
    ]


def _attribute(per_frame: list[list[list[Any]]], index: int) -> tuple[str, str | None]:
    frames = _frames(per_frame)
    return fm.attribute(frames, frames[index]['pts'], TRUTH, step=2)


def test_a_tracked_box_on_the_face_is_a_hit() -> None:
    assert _attribute([[_face(TRUTH, track=3)], [], []], 0) == ('hit', None)


def test_a_detection_that_no_track_reports_is_a_tracker_lifecycle_miss() -> None:
    assert _attribute([[_face(TRUTH, track=-1)], [], []], 0) == ('miss', 'tracker_lifecycle')


def test_no_face_box_anywhere_is_a_detector_miss() -> None:
    far = (0.7, 0.7, 0.8, 0.9)
    assert _attribute([[_face(far, track=1)], [], []], 0) == ('miss', 'detector_miss')


def test_a_box_that_overlaps_but_under_half_is_a_localization_miss() -> None:
    shifted = (0.26, 0.20, 0.36, 0.40)  # IoU 0.25
    assert _attribute([[_face(shifted, track=1)], [], []], 0) == ('miss', 'localization')


def test_a_judged_odd_frame_reads_the_neighbouring_detector_frames() -> None:
    # frames 0 and 2 are detector frames (step 2); frame 1 has no box, frame 0 detected the face
    assert _attribute([[_face(TRUTH)], [], []], 1) == ('miss', 'tracker_lifecycle')
    # a detection two frames away on a detector frame is not a neighbour of frame 1 when both
    # neighbours are empty
    assert _attribute([[], [], [], [], [_face(TRUTH)]], 1) == ('miss', 'detector_miss')


def test_a_frame_off_the_clip_is_not_attributed() -> None:
    frames = _frames([[], []])
    assert fm.attribute(frames, 9.0, TRUTH, step=2) == ('miss', 'no_frame')


@pytest.mark.parametrize(
    ('short_px', 'want'),
    [(40.0, '40-64'), (64.0, '64-96'), (95.9, '64-96'), (200.0, '160+')],
)
def test_frame_size_buckets(short_px: float, want: str) -> None:
    assert fm.frame_size_bucket(short_px) == want


def test_input_size_follows_the_letterbox_scale() -> None:
    # a 40 px face in a 1920 wide frame is 13.3 px in a 640 input
    assert fm.input_px(40.0, 1920, 1080, 640) == pytest.approx(40.0 / 3.0)
    assert fm.input_size_bucket(13.3) == '12-16'


def test_orientation_and_resolution_labels() -> None:
    assert fm.orientation(1080, 1920) == 'portrait'
    assert fm.orientation(1920, 1080) == 'landscape'
    assert fm.orientation(1000, 1000) == 'square'
    assert fm.resolution_label(1920, 1080) == '1920'


def test_unmatched_boxes_keep_only_new_faces_of_the_minimum_size() -> None:
    known = [TRUTH]
    boxes = [
        fm.FaceBox(TRUTH, 1, 0.9),  # already judged
        fm.FaceBox((0.6, 0.1, 0.7, 0.3), -1, 0.7),  # 100 px: new
        fm.FaceBox((0.8, 0.1, 0.82, 0.14), -1, 0.7),  # 20 px: too small
    ]
    got = fm.unmatched_boxes(boxes, known, W, H, min_px=40.0, match_iou=0.3)
    assert [b.box for b in got] == [(0.6, 0.1, 0.7, 0.3)]


def test_crop_ids_are_stable_and_differ_by_source_and_place() -> None:
    a = fm.crop_id('native', 'cv_1', 12.0, (0.1, 0.2, 0.3, 0.4))
    assert a == fm.crop_id('native', 'cv_1', 12.0, (0.1, 0.2, 0.3, 0.4))
    assert a != fm.crop_id('deepstream', 'cv_1', 12.0, (0.1, 0.2, 0.3, 0.4))
    assert a != fm.crop_id('native', 'cv_1', 14.0, (0.1, 0.2, 0.3, 0.4))
    assert a != fm.crop_id('native', 'cv_1', 12.0, (0.1, 0.2, 0.3, 0.41))


def test_attribution_report_over_a_synthetic_arm(tmp_path: Path) -> None:
    clip = 'cv_x'
    # judged moment t=0: truth face P1 at TRUTH; the arm detected it on frame 0 but never tracked it
    dump = tmp_path / 'dump.jsonl'
    rows = _frames([[_face(TRUTH, track=-1)], [], []])
    dump.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    result = tmp_path / 'result.jsonl'
    result.write_text(
        json.dumps({'type': 'file', 'index': 0, 'path': f'/x/{clip}.mp4'})
        + '\n'
        + json.dumps({'type': 'run', 'face_path': 'F', 'interval': 1})
        + '\n'
    )
    truth = {'frames': [{'t_s': 0.0, 'people': ['A']}]}
    identities = {clip: {0.0: {'P1': TRUTH}}}
    arm = fm.ArmDump.load(dump, result)
    report = fm.attribute_arm(
        arm, truth_by_clip={clip: truth}, identities=identities, scrfd_input=640
    )
    assert report.totals == {'faces': 1, 'hit': 0, 'miss': 1}
    assert report.by_cause == {'tracker_lifecycle': 1}
    (miss,) = report.misses
    assert (miss.clip, miss.t_s, miss.identity, miss.cause) == (
        clip,
        0.0,
        'P1',
        'tracker_lifecycle',
    )
    assert miss.size_px == pytest.approx(100.0)
    assert report.by_split['frame_size'] == {'96-160': {'faces': 1, 'miss': 1}}
    assert report.by_split['orientation'] == {'landscape': {'faces': 1, 'miss': 1}}


def _write_arm(
    tmp_path: Path, per_frame: list[list[list[Any]]], name: str = 'arm'
) -> tuple[Path, Path]:
    dump = tmp_path / f'{name}.jsonl'
    dump.write_text('\n'.join(json.dumps(r) for r in _frames(per_frame)) + '\n')
    result = tmp_path / f'{name}_result.jsonl'
    result.write_text(
        json.dumps({'type': 'file', 'index': 0, 'path': '/x/cv_x.mp4'})
        + '\n'
        + json.dumps({'type': 'run', 'face_path': 'F', 'interval': 1})
        + '\n'
    )
    return dump, result


def test_a_clock_lag_moves_the_frame_a_judged_moment_reads(tmp_path: Path) -> None:
    # the face is on frame 0; the judged moment is frame 2's time, as when the truth clock runs two frames ahead
    dump, result = _write_arm(tmp_path, [[_face(TRUTH, track=3)], [], [], [], []])
    t_s = 2 / 30
    truth = {'cv_x': {'frames': [{'t_s': t_s}]}}
    ids = {'cv_x': {t_s: {'P1': TRUTH}}}
    unshifted = fm.attribute_arm(fm.ArmDump.load(dump, result), truth_by_clip=truth, identities=ids)
    shifted = fm.attribute_arm(
        fm.ArmDump.load(dump, result, te.ClockCorrection(2)), truth_by_clip=truth, identities=ids
    )
    assert unshifted.totals['hit'] == 0
    assert shifted.totals['hit'] == 1


def test_a_lag_never_reads_before_the_first_frame(tmp_path: Path) -> None:
    dump, result = _write_arm(tmp_path, [[_face(TRUTH, track=3)], [], [], []])
    arm = fm.ArmDump.load(dump, result, te.ClockCorrection(2))
    assert arm.when('cv_x', 0.0) == 0.0
    assert arm.when('cv_x', 3 / 30) == pytest.approx(1 / 30)
    truth = {'cv_x': {'frames': [{'t_s': 0.0}]}}
    report = fm.attribute_arm(arm, truth_by_clip=truth, identities={'cv_x': {0.0: {'P1': TRUTH}}})
    assert report.totals['hit'] == 1


def test_a_second_box_on_the_same_face_is_dropped_by_score() -> None:
    boxes = [
        fm.FaceBox((0.6, 0.1, 0.7, 0.3), -1, 0.6),
        fm.FaceBox((0.605, 0.1, 0.705, 0.3), 4, 0.9),
    ]
    got = fm.unmatched_boxes(boxes, [], W, H, min_px=40.0, match_iou=0.3)
    assert [b.score for b in got] == [0.9]


def test_lifecycle_detail_tells_a_late_birth_from_a_face_never_reported() -> None:
    late = _frames([[_face(TRUTH)], [], [_face(TRUTH)], [], [_face(TRUTH, track=5)]])
    never = _frames([[_face(TRUTH)], [], [_face(TRUTH)], [], [_face(TRUTH)]])
    ended = _frames([[_face(TRUTH, track=5)], [], [_face(TRUTH)], [], [_face(TRUTH)]])
    gap = _frames([[_face(TRUTH, track=5)], [], [_face(TRUTH)], [], [_face(TRUTH, track=6)]])
    assert fm.lifecycle_detail(late, 2, TRUTH) == 'born_later'
    assert fm.lifecycle_detail(never, 2, TRUTH) == 'never_reported'
    assert fm.lifecycle_detail(ended, 2, TRUTH) == 'ended_early'
    assert fm.lifecycle_detail(gap, 2, TRUTH) == 'between'
