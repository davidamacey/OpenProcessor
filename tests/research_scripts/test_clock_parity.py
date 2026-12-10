"""The clock parity check (scripts/research/video/clock_parity.py) on hand-made dumps and ffprobe output."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.research.video import clock_parity as cp


if TYPE_CHECKING:
    from pathlib import Path


def _probe(start: str, pts: list[str]) -> str:
    return json.dumps({'format': {'start_time': start}, 'frames': [{'pts_time': p} for p in pts]})


def test_the_native_dump_is_read_line_by_line_and_noise_is_ignored() -> None:
    text = 'running 1 test\nCLOCK\t/a.mp4\t0.500000\t0.000000\nCLOCK\t/b.mp4\t0.0\t0.5\nok\n'
    assert cp.parse_native(text) == {'/a.mp4': cp.Clock(0.5, 0.0), '/b.mp4': cp.Clock(0.0, 0.5)}


def test_the_first_frame_is_the_earliest_pts_less_the_start() -> None:
    # decode order I P B B: the I frame is not the earliest only when frames reorder past it
    got = cp.probe_clock(_probe('0.066667', ['0.066667', '0.166667', '0.100000', '0.133333']))
    assert got.start_s == pytest.approx(0.066667)
    assert got.first_pts_s == pytest.approx(0.0)


def test_a_clip_without_frames_is_an_error() -> None:
    with pytest.raises(ValueError, match='no video frame'):
        cp.probe_clock(_probe('0.0', []))


def test_a_start_that_differs_by_more_than_the_tolerance_is_named() -> None:
    reference = {'/a.mp4': cp.Clock(0.5, 0.0)}
    bad = cp.disagreements({'/a.mp4': cp.Clock(0.0, 0.0)}, reference, 0.001)
    assert len(bad) == 1
    assert 'start 0.000000 s, ffprobe 0.500000 s' in bad[0]


def test_a_first_frame_that_differs_is_named_and_agreement_is_silent() -> None:
    reference = {'/a.mp4': cp.Clock(0.0, 0.0), '/b.mp4': cp.Clock(0.0, 0.5)}
    native = {'/a.mp4': cp.Clock(0.0, 0.0667), '/b.mp4': cp.Clock(0.0, 0.5004)}
    bad = cp.disagreements(native, reference, 0.001)
    assert bad == ['/a.mp4: first frame 0.066700 s, ffprobe 0.000000 s']


def test_a_clip_the_native_side_skipped_is_a_failure() -> None:
    assert cp.disagreements({}, {'/a.mp4': cp.Clock(0.0, 0.0)}, 0.001) == [
        '/a.mp4: the native side gave no clock'
    ]


def test_main_exits_one_on_a_disagreement_and_zero_on_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listing = tmp_path / 'clips.txt'
    listing.write_text('/a.mp4\n')
    dump = tmp_path / 'dump.txt'
    monkeypatch.setattr(cp, 'ffprobe_clock', lambda _path: cp.Clock(0.5, 0.0))
    dump.write_text('CLOCK\t/a.mp4\t0.0\t0.5\n')
    assert cp.main(['--list', str(listing), '--native', str(dump)]) == 1
    dump.write_text('CLOCK\t/a.mp4\t0.5\t0.0\n')
    assert cp.main(['--list', str(listing), '--native', str(dump)]) == 0


def test_a_dts_only_listing_is_read_and_a_clip_ffprobe_cannot_clock_is_skipped_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listing = json.dumps(
        {'format': {'start_time': '0.0'}, 'frames': [{'pts_time': 'N/A', 'pkt_dts_time': '0.04'}]}
    )
    assert cp.probe_clock(listing) == cp.Clock(0.0, 0.04)
    clips = tmp_path / 'clips.txt'
    clips.write_text('/a.mp4\n')
    dump = tmp_path / 'dump.txt'
    dump.write_text('CLOCK\t/a.mp4\t0.0\t0.0\n')

    def no_clock(_path: str) -> cp.Clock:
        msg = 'no frames'
        raise ValueError(msg)

    monkeypatch.setattr(cp, 'ffprobe_clock', no_clock)
    assert cp.main(['--list', str(clips), '--native', str(dump)]) == 0
