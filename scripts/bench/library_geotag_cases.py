#!/usr/bin/env python3
"""Build the GPX geotag cases of the metadata parity harness (gate row 3) from public data.

The track is a public GoPro clip's own GPMF track (``video_testset/gpmf``), exported to GPX with
``exiftool -p gpx.fmt -ee3`` (the reference the harness already names). The photos are copies of a
public photo set: their GPS is removed and their capture time (``DateTimeOriginal``, read as UTC) is
set to whole seconds spread evenly inside the track. The position each photo must get is stated from
the track itself, by linear interpolation between the two fixes around its time.

    library_geotag_cases.py --video clip.mp4 --photos DIR --out OUT [--count 60]

Writes ``OUT/photos/*.jpg`` with ``OUT/photos/track.gpx`` beside them, as a person keeps a track
with the photos, and ``OUT/cases.json``: ``[{"file", "gpx", "geosync_s", "time_utc", "expected"}]``.
Load ``OUT/photos`` into a library (the folder's metadata scan stores the GPX as a track), then run
``library_metadata_parity.py geotag --root OUT/photos --cases OUT/cases.json --api-base URL
--project SLUG``: the harness geotags the unplaced photos of the cases' time window from that
track through the library's route, then reads what the library serves. The harness scores against
ExifTool's own ``-geotag``; ``expected`` is the independent check of that reference and is verified
here against it by ``--verify``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
import xml.etree.ElementTree as ET  # nosec B405  parses ExifTool's own GPX output
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.library_metadata_parity import (
    GEOTAG_TOL_DEG,
    MIN_GEOTAG_PHOTOS,
    ParityError,
    find_gpx_fmt,
    parse_gpx,
    reference_geotag,
    run_exiftool,
)


DEFAULT_COUNT = MIN_GEOTAG_PHOTOS + 10
GPX_NAME = 'track.gpx'
INTERP_TOL_DEG = 1e-5  # ExifTool interpolates in a local frame; the spec is the straight line


def _t(value: str) -> datetime:
    return datetime.fromisoformat(value.removesuffix('Z')).replace(tzinfo=UTC)


def photo_times(points: list[dict[str, Any]], count: int) -> list[datetime]:
    """``count`` whole-second UTC times evenly inside the first and last fix (a short track repeats
    seconds: photos of one second still differ in file)."""
    first = _t(points[0]['t_utc']).replace(microsecond=0) + timedelta(seconds=1)
    last = _t(points[-1]['t_utc']).replace(microsecond=0)
    span = int((last - first).total_seconds())
    if span < 1 or count < 2:
        raise ParityError('the track needs two whole seconds inside it and two photos')
    return [first + timedelta(seconds=round(i * span / (count - 1))) for i in range(count)]


def expected_position(points: list[dict[str, Any]], when: datetime) -> dict[str, float]:
    """The position of ``when`` on the track: the straight line between the fixes around it."""
    for a, b in itertools.pairwise(points):
        ta, tb = _t(a['t_utc']), _t(b['t_utc'])
        if ta <= when <= tb:
            span = (tb - ta).total_seconds()
            f = 0.0 if span == 0 else (when - ta).total_seconds() / span
            return {
                'lat': a['lat'] + f * (b['lat'] - a['lat']),
                'lon': a['lon'] + f * (b['lon'] - a['lon']),
            }
    raise ParityError(f'{when.isoformat()} is outside the track')


def source_photos(directory: Path, count: int) -> list[Path]:
    found = sorted(p for p in directory.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg'})
    if len(found) < count:
        raise ParityError(f'{directory} holds {len(found)} JPEGs; {count} asked')
    return found[:count]


def stamp_photo(path: Path, when: datetime) -> None:
    """Remove the GPS block and set the capture time (read as UTC) on a copy."""
    run_exiftool(
        [
            '-overwrite_original',
            '-q',
            '-GPS:all=',
            f'-DateTimeOriginal={when:%Y:%m:%d %H:%M:%S}',
            '-OffsetTimeOriginal=+00:00',
            str(path),
        ]
    )


def _time_of(point: ET.Element) -> str:
    """The text of a track point's ``<time>``; empty for a point with none."""
    return next((c.text or '' for c in point if c.tag.endswith('time')), '')


def one_point_per_second(gpx_text: str) -> str:
    """The GPX with at most one point per whole second (the first of it) and its last point, the
    rate of a phone or handheld logger. The library keeps a GPX like this (``thin_per_second`` of
    ``src/domain/gps_track.py``), so a GPX with two fixes in one second is geotagged from other
    fixes than ExifTool uses. A point with no ``<time>`` (the position of the file's own atom that
    ``gpx.fmt`` puts first) is dropped: neither ``-geotag`` nor the library can place a photo by
    it. A text that needs no change comes back untouched."""
    root = ET.fromstring(gpx_text)  # nosec B314  ExifTool's own output
    dropped = 0
    for segment in root.iter():
        if not segment.tag.endswith('trkseg'):
            continue
        for point in [el for el in segment if not _time_of(el)]:
            segment.remove(point)
            dropped += 1
        seconds = [_time_of(el)[:19] for el in segment]
        if not seconds:
            continue
        keep = [i for i, s in enumerate(seconds) if i == 0 or s != seconds[i - 1]]
        if keep[-1] != len(seconds) - 1:
            keep.append(len(seconds) - 1)
        for i in reversed(range(len(seconds))):
            if i not in keep:
                segment.remove(segment[i])
                dropped += 1
    if not dropped:
        return gpx_text
    ET.register_namespace('', root.tag.partition('}')[0].lstrip('{'))
    return ET.tostring(root, encoding='unicode', xml_declaration=False)


def build(video: Path, photos: Path, out: Path, count: int, fmt: Path) -> list[dict[str, Any]]:
    gpx_text = one_point_per_second(run_exiftool(['-p', str(fmt), '-ee3', str(video)]))
    points = parse_gpx(gpx_text)
    if len(points) < 2:
        raise ParityError(f'{video} has no GPS track ExifTool can export')
    times = photo_times(points, count)
    sources = source_photos(photos, count)
    (out / 'photos').mkdir(parents=True, exist_ok=True)
    gpx = out / 'photos' / GPX_NAME
    gpx.write_text(gpx_text, encoding='utf-8')
    cases = []
    for i, (src, when) in enumerate(zip(sources, times, strict=True)):
        name = f'geotag_{i:03d}{src.suffix.lower()}'
        copy = out / 'photos' / name
        shutil.copy2(src, copy)
        stamp_photo(copy, when)
        cases.append(
            {
                'file': name,
                'gpx': str(gpx.resolve()),
                'geosync_s': 0,
                'time_utc': when.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'expected': expected_position(points, when),
            }
        )
    (out / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n', encoding='utf-8')
    return cases


def verify(cases: list[dict[str, Any]], photos: Path) -> list[str]:
    """Cases whose ExifTool ``-geotag`` position is not the track's own interpolation."""
    bad = []
    for case in cases:
        ref = reference_geotag(photos / case['file'], Path(case['gpx']), 0)
        want = case['expected']
        if ref is None or not (
            math.isclose(ref['lat'], want['lat'], abs_tol=INTERP_TOL_DEG)
            and math.isclose(ref['lon'], want['lon'], abs_tol=INTERP_TOL_DEG)
        ):
            bad.append(case['file'])
    return bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--photos', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=DEFAULT_COUNT)
    p.add_argument('--gpx-fmt', type=Path)
    p.add_argument('--verify', action='store_true', help='check ExifTool agrees with the track')
    args = p.parse_args(argv)
    try:
        cases = build(args.video, args.photos, args.out, args.count, find_gpx_fmt(args.gpx_fmt))
        bad = verify(cases, args.out / 'photos') if args.verify else []
    except ParityError as exc:
        sys.stderr.write(f'library_geotag_cases: {exc}\n')
        return 2
    sys.stdout.write(
        f'{len(cases)} cases in {args.out / "cases.json"}; tolerance {GEOTAG_TOL_DEG}\n'
    )
    if bad:
        sys.stderr.write(f'ExifTool and the track disagree on: {bad[:5]}\n')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
