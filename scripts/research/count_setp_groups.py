#!/usr/bin/env python3
"""Count the bursts of set P (read only; prints numbers, never a file name).

Reads each JPEG's ``DateTimeOriginal`` (EXIF 0x9003) with Pillow and prints: photos, photos with a
capture time, and the groups of at least ``--min-size`` photos whose neighbours (in time order) are at
most ``--window`` seconds apart: the burst window of run R4. Capture times have a one-second
resolution, so photos taken in the same second are neighbours 0 seconds apart.

    count_setp_groups.py SET_P_DIR [--window 10] [--min-size 3]
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image


EXIF_IFD = 0x8769
DATETIME_ORIGINAL = 0x9003


def capture_time(path: Path) -> dt.datetime | None:
    """The photo's ``DateTimeOriginal``, or None when it has none or cannot be read."""
    try:
        with Image.open(path) as im:
            raw = im.getexif().get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL)
        return (
            dt.datetime.strptime(str(raw), '%Y:%m:%d %H:%M:%S').replace(tzinfo=dt.UTC)
            if raw
            else None
        )
    except (OSError, ValueError):
        return None


def group_sizes(times: list[dt.datetime | None], window_s: float, min_size: int) -> list[int]:
    """Sizes of the chains of at least ``min_size`` timed photos, each neighbour pair at most
    ``window_s`` seconds apart. A photo without a time is not counted."""
    ordered = sorted(t for t in times if t is not None)
    sizes: list[int] = []
    run = 1 if ordered else 0
    for prev, cur in itertools.pairwise(ordered):
        if (cur - prev).total_seconds() <= window_s:
            run += 1
        else:
            sizes.append(run)
            run = 1
    if run:
        sizes.append(run)
    return [s for s in sizes if s >= min_size]


def report(times: list[dt.datetime | None], window_s: float, min_size: int) -> dict[str, object]:
    """The numbers the note holds."""
    sizes = group_sizes(times, window_s, min_size)
    return {
        'photos': len(times),
        'with_capture_time': sum(1 for t in times if t is not None),
        'window_s': window_s,
        'min_size': min_size,
        'groups': len(sizes),
        'photos_in_groups': sum(sizes),
        'group_size_counts': {str(k): v for k, v in sorted(Counter(sizes).items())},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('root', type=Path)
    parser.add_argument('--window', type=float, default=10.0)
    parser.add_argument('--min-size', type=int, default=3)
    args = parser.parse_args(argv)
    times = [capture_time(p) for p in sorted(args.root.rglob('*.jpg'))]
    print(json.dumps(report(times, args.window, args.min_size), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
