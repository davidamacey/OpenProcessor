#!/usr/bin/env python3
"""Count the bursts of a private photo tree (read only; prints numbers, never a file name).

Reads each JPEG's ``DateTimeOriginal`` (EXIF 0x9003) and camera (``Make``, ``Model``, body serial)
with Pillow and prints: photos, photos with a capture time, and the groups of at least
``--min-size`` photos of one camera whose neighbours (in time order) are at most ``--window``
seconds apart: the burst window of run R4. Capture times have a one-second resolution, so photos
taken in the same second are neighbours 0 seconds apart.

``--private-list`` writes the groups (paths relative to the tree) to a file that stays private.

    count_setp_groups.py TREE [--window 10] [--min-size 3] [--threads 8] [--private-list OUT.json]
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image


EXIF_IFD = 0x8769
DATETIME_ORIGINAL = 0x9003
MAKE, MODEL = 0x010F, 0x0110
BODY_SERIAL = 0xA431
CHUNK = 2000

Entry = tuple[dt.datetime | None, str]


def capture_info(path: Path) -> Entry:
    """``(DateTimeOriginal, camera key)`` of a photo; the time is None when missing or unreadable."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(EXIF_IFD)
            raw = sub.get(DATETIME_ORIGINAL)
            camera = '|'.join(
                str(v) for v in (exif.get(MAKE), exif.get(MODEL), sub.get(BODY_SERIAL))
            )
        when = dt.datetime.strptime(str(raw), '%Y:%m:%d %H:%M:%S').replace(tzinfo=dt.UTC)
        return (when if raw else None), camera
    except (OSError, ValueError):
        return None, ''


def burst_groups(entries: list[Entry], window_s: float, min_size: int) -> list[list[int]]:
    """Indices of each chain of at least ``min_size`` photos of one camera, time order, each
    neighbour pair at most ``window_s`` seconds apart. A photo without a time is not counted."""
    by_camera: dict[str, list[tuple[dt.datetime, int]]] = defaultdict(list)
    for index, (when, camera) in enumerate(entries):
        if when is not None:
            by_camera[camera].append((when, index))
    groups: list[list[int]] = []
    for timed in by_camera.values():
        timed.sort()
        run = [timed[0][1]]
        for (prev, _), (cur, index) in itertools.pairwise(timed):
            if (cur - prev).total_seconds() <= window_s:
                run.append(index)
            else:
                groups.append(run)
                run = [index]
        groups.append(run)
    return [g for g in groups if len(g) >= min_size]


def report(entries: list[Entry], window_s: float, min_size: int) -> dict[str, object]:
    """The numbers the note holds."""
    sizes = [len(g) for g in burst_groups(entries, window_s, min_size)]
    return {
        'photos': len(entries),
        'with_capture_time': sum(1 for t, _ in entries if t is not None),
        'window_s': window_s,
        'min_size': min_size,
        'groups': len(sizes),
        'photos_in_groups': sum(sizes),
        'group_size_counts': {str(k): v for k, v in sorted(Counter(sizes).items())},
    }


def read_all(paths: list[Path], threads: int) -> list[Entry]:
    """Capture info of every path, ``threads`` at a time, in bounded chunks."""
    out: list[Entry] = []
    with ThreadPoolExecutor(threads) as pool:
        for start in range(0, len(paths), CHUNK):
            out.extend(pool.map(capture_info, paths[start : start + CHUNK]))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('root', type=Path)
    parser.add_argument('--window', type=float, default=10.0)
    parser.add_argument('--min-size', type=int, default=3)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--private-list', type=Path, default=None)
    args = parser.parse_args(argv)
    suffixes = {'.jpg', '.jpeg'}
    paths = sorted(p for p in args.root.rglob('*') if p.suffix.lower() in suffixes)
    entries = read_all(paths, args.threads)
    if args.private_list is not None:
        groups = burst_groups(entries, args.window, args.min_size)
        listing = [[paths[i].relative_to(args.root).as_posix() for i in g] for g in groups]
        args.private_list.write_text(json.dumps({'window_s': args.window, 'groups': listing}))
        args.private_list.chmod(0o600)
    print(json.dumps(report(entries, args.window, args.min_size), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
