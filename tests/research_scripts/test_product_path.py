"""scripts/research/photo_quality/product_path.py: the Q3 and QB rows of plan 17 section 3.3 on hand-built rows.

What is checked: the Eyeblink8 tag truth (closed only when both eyes are fully closed, open only outside a blink,
an eye not seen left out), the canvases of the native run and the face-size sweep, that Q3 eyes scores Q0's own
scoring halves with the frozen cut and counts SCRFD misses apart, the smile filter, the pooled frames, the burst
pick (open eyes first, then the sharpest face), crop parity normalised by the inter-ocular distance, and that a
wire with no ``expressions`` branch is refused rather than guessed.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from scripts.research.photo_quality import eyes, product_path as pp


CUT = 0.35
TAG = """#eye-blink annotation file version 1.1
#start
0:-1:X:X:X:X:X:1:2:3:4:5:6:7:8:9:10:11:12
3:1:X:C:X:C:X:1:2:3:4:5:6:7:8:9:10:11:12
6:1:X:C:X:X:X:1:2:3:4:5:6:7:8:9:10:11:12
9:-1:X:X:N:X:X:1:2:3:4:5:6:7:8:9:10:11:12
not a frame line
"""


def test_the_tag_truth_follows_the_registered_rule() -> None:
    frames = pp.read_tag(TAG)
    assert [(f.frame, f.blink, f.truth) for f in frames] == [
        (0, -1, 'open'),
        (3, 1, 'closed'),
        (6, 1, None),  # half closed: left out
        (9, -1, None),  # an eye not seen: left out
    ]
    with pytest.raises(pp.RowError, match='#start'):
        pp.read_tag('0:-1:X')


@pytest.mark.parametrize(('side', 'canvas'), [(None, 320), (64, 320), (128, 320), (256, 640)])
def test_the_face_is_centred_on_the_registered_canvas(side: int | None, canvas: int) -> None:
    face = np.full((100, 100, 3), 7, dtype=np.uint8)
    out = pp.on_canvas(face, side)
    s = 100 if side is None else side
    assert out.shape == (canvas, canvas, 3)
    lo = (canvas - s) // 2
    assert out[lo + s // 2, lo + s // 2].tolist() == [7, 7, 7]
    assert out[0, 0].tolist() == [pp.GREY] * 3


def _q0(n: int) -> list[dict[str, Any]]:
    return [{'found': i % 10 != 0, 'side_px': 100.0, 'closed_label': i % 2} for i in range(n)]


def test_q3_eyes_scores_q0s_scoring_halves_with_the_frozen_cut() -> None:
    q0 = _q0(42)  # 37 usable: the two halves differ in size
    rows = [
        {'found': True, 'judged': True, 'closed_label': r['closed_label'],
         'eyes_closed': 0.9 if r['closed_label'] else 0.1}
        for r in q0
    ]  # fmt: skip
    rows[1] = {'found': False, 'closed_label': 1}
    result = pp.q3_eyes(rows, q0, CUT)
    usable = [i for i, r in enumerate(q0) if r['found']]
    assert len(result['halves']) == 10
    for half, seed in zip(result['halves'], [s for s in pp.SEEDS for _ in (0, 1)], strict=True):
        assert half['seed'] == seed
    a, b = eyes.halves(len(usable), 0)
    assert len(a) != len(b)
    assert result['halves'][0]['q0_n'] == len(b)
    assert result['halves'][1]['q0_n'] == len(a)
    assert all(h['precision'] == 1.0 and h['recall'] == 1.0 for h in result['halves'])
    assert result['not_found_share'] == pytest.approx(1 / 42)
    assert result['passes']
    with pytest.raises(pp.RowError, match='not the same images'):
        pp.q3_eyes(rows[:-1], q0, CUT)


def test_q3_eyes_misses_when_scrfd_misses_more_than_a_tenth() -> None:
    q0 = _q0(40)
    rows = [
        {'found': i >= 5, 'judged': True, 'closed_label': 0, 'eyes_closed': 0.0} for i in range(40)
    ]
    assert not pp.q3_eyes(rows, q0, CUT)['passes']


def test_q3_smile_keeps_judged_frontal_faces_of_64_px() -> None:
    base = {'found': True, 'judged': True, 'smile_label': 1, 'smile': 0.9}
    rows = [
        {**base, 'side_px': 80.0, 'yaw_deg': 5.0},
        {**base, 'side_px': 50.0, 'yaw_deg': 5.0},
        {**base, 'side_px': 80.0, 'yaw_deg': math.degrees(0.5)},
        {**base, 'judged': False, 'side_px': 80.0, 'yaw_deg': 0.0},
        {**base, 'side_px': 80.0, 'yaw_deg': -10.0, 'smile': 0.1, 'smile_label': 0},
    ]
    result = pp.q3_smile(rows, 0.3236)
    assert result['usable'] == 2
    assert result['passes']


def _frame(
    video: str, frame: int, blink: int, closed: float, sharp: float, **kw: Any
) -> dict[str, Any]:
    truth = 'closed' if closed > 0.5 and blink != -1 else ('open' if blink == -1 else None)
    return {'video': video, 'frame': frame, 'blink': blink, 'truth': truth, 'found': True,
            'judged': True, 'eyes_closed': closed, 'sharpness': sharp, **kw}  # fmt: skip


def test_qb_frames_pools_the_labelled_judged_frames() -> None:
    rows = [
        _frame('1', 0, -1, 0.1, 1.0),
        _frame('1', 3, 1, 0.9, 1.0),
        _frame('2', 0, -1, 0.2, 1.0),
        _frame('2', 3, 2, 0.9, 1.0),
        {**_frame('2', 6, 2, 0.9, 1.0), 'truth': None},
    ]
    result = pp.qb_frames(rows, CUT)
    assert result['labelled'] == 4
    assert result['pooled']['precision'] == 1.0
    assert result['pooled']['recall'] == 1.0
    assert set(result['videos']) == {'1', '2'}
    assert result['passes']


def test_the_burst_pick_puts_open_eyes_first_then_the_sharpest_face() -> None:
    frames = [
        _frame('1', 0, -1, 0.1, 2.0),
        _frame('1', 3, 1, 0.9, 9.0),  # sharper, but eyes closed
        _frame('1', 6, -1, 0.2, 3.0),
        {**_frame('1', 9, -1, 0.0, 99.0), 'judged': False},  # no judged face: never on top
    ]
    top = pp.pick_top(frames, CUT)
    assert top is not None
    assert top['frame'] == 6
    assert pp.pick_top([{**frames[0], 'judged': False}], CUT) is None


def test_qb_bursts_pads_each_blink_by_half_a_second() -> None:
    rows = [_frame('1', f, -1, 0.1, 1.0) for f in range(0, 100, 3)]
    rows[10] = _frame('1', 30, 1, 0.9, 50.0)
    rows[30] = _frame('1', 90, 2, 0.9, 50.0)
    result = pp.qb_bursts(rows, CUT)
    assert result['bursts'] == 2
    assert result['open_on_top'] == 2
    assert result['passes']
    alone = [
        _frame('1', 30, 1, 0.9, 1.0),
        _frame('1', 60, -1, 0.1, 1.0),
    ]  # 30 frames away: not in the burst
    assert pp.qb_bursts(alone, CUT)['open_on_top'] == 0


def test_a_c1_normalises_by_the_inter_ocular_distance() -> None:
    theirs = np.zeros((478, 2))
    theirs[eyes.EYE_CORNERS[0]] = [0.0, 0.0]
    theirs[eyes.EYE_CORNERS[1]] = [100.0, 0.0]
    ours = theirs + np.array([1.0, 0.0])  # 1 px everywhere: 0.01 of the distance
    row = {'judged': True, 'eyes_closed': 0.1, 'mesh': ours.tolist(),
           'mediapipe': {'points': theirs.tolist(), 'closed': 0.2}}  # fmt: skip
    result = pp.a_c1([row], CUT)
    assert result['nme_median'] == pytest.approx(0.01)
    assert result['decision_agreement'] == 1.0
    assert result['passes']
    far = {**row, 'mesh': (theirs + np.array([3.0, 0.0])).tolist()}
    assert not pp.a_c1([far], CUT)['passes']


def test_a_wire_with_no_expressions_branch_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.domain import frame_engine_wire as wire

    monkeypatch.delattr(wire, 'ExpressionSpec', raising=False)
    monkeypatch.delattr(wire, 'FACE_MESH', raising=False)
    with pytest.raises(pp.RowError, match='no expressions branch'):
        pp.expression_plan()
    with pytest.raises(pp.RowError, match='no FACE_MESH output'):
        pp._wire_name('FACE_MESH')


def test_the_expression_plan_parses_and_its_outputs_are_read_by_their_wire_names() -> None:
    from src.domain import frame_engine_wire as wire

    plan = pp.expression_plan()
    assert wire.parse_plan(plan.to_json(), has_boxes=False) == plan
    assert pp._wire_name('FACE_EXPRESSIONS') == 'face_expressions'
    assert pp._wire_name('FACE_EXPRESSED') == 'face_expressed'
