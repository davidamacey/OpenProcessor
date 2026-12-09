"""The video gate's scoring (scripts/research/video/video_gate.py) on tiny hand-made tracks and detections."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.research.video import video_gate as vg


if TYPE_CHECKING:
    from pathlib import Path


def _obj(track: int, x: float, cls: int = 0) -> dict[str, object]:
    return {'id': track, 'class': cls, 'ltwh': [x, 0.0, 10.0, 10.0]}


def _write(path: Path, frames: list[list[dict[str, object]]], ref: int = 0) -> None:
    lines = [json.dumps({'ref': str(ref), 'objects': f}) for f in frames]
    path.write_text('\n'.join(lines) + '\n')


def test_identical_tracks_score_idf1_one_and_no_switches(tmp_path: Path) -> None:
    frames = [[_obj(1, float(k))] for k in range(10)]
    _write(tmp_path / 'a.jsonl', frames)
    _write(tmp_path / 'b.jsonl', frames)
    got = vg.replay_scores(tmp_path / 'a.jsonl', tmp_path / 'b.jsonl')
    assert got['idf1'] == pytest.approx(1.0)
    assert got['native_id_switches_vs_ds'] == 0


def test_a_track_that_changes_id_halfway_is_one_switch_each_way_round(tmp_path: Path) -> None:
    ds = [[_obj(1, float(k))] for k in range(10)]
    native = [[_obj(1 if k < 5 else 2, float(k))] for k in range(10)]
    _write(tmp_path / 'ds.jsonl', ds)
    _write(tmp_path / 'nat.jsonl', native)
    got = vg.replay_scores(tmp_path / 'ds.jsonl', tmp_path / 'nat.jsonl')
    assert got['native_id_switches_vs_ds'] == 1
    assert got['ds_id_switches_vs_native'] == 0
    assert got['idf1'] == pytest.approx(0.5)


def test_boxes_of_another_class_never_pair(tmp_path: Path) -> None:
    _write(tmp_path / 'a.jsonl', [[_obj(1, 0.0, cls=0)]])
    _write(tmp_path / 'b.jsonl', [[_obj(1, 0.0, cls=2)]])
    assert vg.replay_scores(tmp_path / 'a.jsonl', tmp_path / 'b.jsonl')['idf1'] == 0.0


def test_a_frame_count_mismatch_is_refused(tmp_path: Path) -> None:
    _write(tmp_path / 'a.jsonl', [[_obj(1, 0.0)]] * 3)
    _write(tmp_path / 'b.jsonl', [[_obj(1, 0.0)]] * 2)
    with pytest.raises(ValueError, match='frames'):
        vg.replay_scores(tmp_path / 'a.jsonl', tmp_path / 'b.jsonl')


def test_detection_match_is_one_to_one_and_class_gated() -> None:
    ref = [(0, (0.0, 0.0, 10.0, 10.0)), (0, (50.0, 0.0, 60.0, 10.0)), (5, (0.0, 0.0, 10.0, 10.0))]
    hyp = [(0, (0.5, 0.0, 10.5, 10.0)), (0, (0.6, 0.0, 10.6, 10.0))]
    got = vg.match_detections(ref, hyp)
    assert (got.tp, got.fp, got.fn) == (1, 1, 2)


def test_f1_of_two_thirds() -> None:
    c = vg.Counts(tp=2, fp=1, fn=1)
    assert c.f1 == pytest.approx(2 / 3)


def test_bootstrap_flags_a_clearly_worse_native_and_not_an_equal_one() -> None:
    good = {f'c{i}': vg.ClipFacts(10, 10, (1,), 1) for i in range(30)}
    bad = {f'c{i}': vg.ClipFacts(6, 10, (3,), 1) for i in range(30)}
    worse = vg.paired_bootstrap(bad, good, resamples=500)
    assert worse['purity']['significantly_worse']
    assert worse['tracks_per_appearance']['significantly_worse']
    same = vg.paired_bootstrap(good, good, resamples=500)
    assert not any(
        same[k]['significantly_worse'] for k in ('purity', 'coverage', 'tracks_per_appearance')
    )
    assert not same['purity']['point_worse']


def test_vram_apps_of_one_card_are_parsed_and_others_left_out() -> None:
    from scripts.research.video import gate_vram

    text = 'GPU-a, 100, 1286\nGPU-b, 200, 5654\nGPU-a, 300, 294\nGPU-a, x, 1\n'
    assert gate_vram.parse_apps(text, 'GPU-a') == {100: 1286, 300: 294}
