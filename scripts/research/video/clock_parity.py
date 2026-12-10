"""The native demuxer's presentation clock against FFmpeg's, on a list of clips.

For each clip the native side prints ``CLOCK <path> <start_s> <first_pts_s>``: the presentation start of the container
(the earliest start of its audio and video streams, FFmpeg's ``start_time``) and the presentation time the first
shown video frame gets, counted from that start. ``ffprobe`` gives the references: the format's ``start_time``, and the
earliest video frame ``pts_time`` less that start. A clip passes when both agree within ``--tolerance`` seconds.

    python -I clock_parity.py --list clips.txt                 # runs the native dump itself (needs a built crate)
    python -I clock_parity.py --list clips.txt --native dump.txt   # reads a saved dump instead

The dump is the ignored test ``clock_dump`` of ``engine/crates/gpu_video/tests/set_v_demux.rs``, run through
``scripts/dev/native_cargo.sh``. ISO/IEC 14496-12 edit lists and FFmpeg's ``start_time`` are the two sides' common rule.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple


if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT: Final = Path(__file__).resolve().parents[3]
TOLERANCE_S: Final = 0.001
PROBE_FRAMES: Final = 32


class Clock(NamedTuple):
    start_s: float
    first_pts_s: float


def parse_native(text: str) -> dict[str, Clock]:
    """``{path: Clock}`` from the ``CLOCK`` lines of the native dump; other lines are ignored."""
    out: dict[str, Clock] = {}
    for line in text.splitlines():
        parts = line.strip().split('\t')
        if len(parts) == 4 and parts[0] == 'CLOCK':
            out[parts[1]] = Clock(float(parts[2]), float(parts[3]))
    return out


def probe_clock(ffprobe_json: str) -> Clock:
    """FFmpeg's clock from ``ffprobe -of json -show_entries format=start_time:frame=pts_time`` output."""
    data = json.loads(ffprobe_json)
    start = float(data['format']['start_time'])
    times = [
        float(f[key])
        for f in data.get('frames', [])
        if (key := 'pts_time' if f.get('pts_time', 'N/A') != 'N/A' else 'pkt_dts_time') in f
        and f[key] != 'N/A'
    ]
    if not times:
        msg = 'ffprobe listed no video frame with a pts_time'
        raise ValueError(msg)
    return Clock(start, min(times) - start)


def ffprobe_clock(path: str) -> Clock:
    argv = [
        'ffprobe',
        '-v',
        'error',
        '-select_streams',
        'v:0',
        '-read_intervals',
        f'%+#{PROBE_FRAMES}',
        '-show_entries',
        'format=start_time:frame=pts_time,pkt_dts_time',
        '-of',
        'json',
        path,
    ]
    done = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=60)  # nosec B603  fixed argv, no shell
    return probe_clock(done.stdout)


def disagreements(
    native: dict[str, Clock], reference: dict[str, Clock], tolerance_s: float
) -> list[str]:
    """One sentence per clip whose native clock differs from FFmpeg's by more than ``tolerance_s``."""
    out: list[str] = []
    for path in sorted(reference):
        got, want = native.get(path), reference[path]
        if got is None:
            out.append(f'{path}: the native side gave no clock')
        elif abs(got.start_s - want.start_s) > tolerance_s:
            out.append(f'{path}: start {got.start_s:.6f} s, ffprobe {want.start_s:.6f} s')
        elif abs(got.first_pts_s - want.first_pts_s) > tolerance_s:
            out.append(
                f'{path}: first frame {got.first_pts_s:.6f} s, ffprobe {want.first_pts_s:.6f} s'
            )
    return out


def run_native(listing: Path) -> str:
    env = {**os.environ, 'OP_VIDEO_CLOCK_LIST': str(listing)}
    argv = [
        str(ROOT / 'scripts/dev/native_cargo.sh'),
        'cargo',
        'test',
        '-p',
        'gpu_video',
        '--locked',
        '--test',
        'set_v_demux',
        'clock_dump',
        '--',
        '--ignored',
        '--nocapture',
    ]
    done = subprocess.run(argv, capture_output=True, text=True, check=True, env=env, timeout=3600)  # nosec B603  fixed argv, no shell
    return done.stdout


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    ap.add_argument('--list', type=Path, required=True, help='file with one clip path per line')
    ap.add_argument('--native', type=Path, help='a saved native dump instead of running the test')
    ap.add_argument('--tolerance', type=float, default=TOLERANCE_S, help='seconds (default 0.001)')
    args = ap.parse_args(argv)
    clips = [line.strip() for line in args.list.read_text().splitlines() if line.strip()]
    native = parse_native(args.native.read_text() if args.native else run_native(args.list))
    reference: dict[str, Clock] = {}
    skipped: list[str] = []
    for clip in clips:
        try:
            reference[clip] = ffprobe_clock(clip)
        except (ValueError, KeyError, subprocess.SubprocessError) as error:
            skipped.append(f'{clip}: ffprobe gave no clock ({error})')
    bad = disagreements(native, reference, args.tolerance)
    for line in [*skipped, *bad]:
        print(line)
    print(
        f'{len(reference) - len(bad)} of {len(reference)} clips agree with ffprobe '
        f'({len(skipped)} without an ffprobe clock)'
    )
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
