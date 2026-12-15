#!/usr/bin/env python3
"""Parity harness of the metadata phase (P2a-0): what the product serves against ExifTool.

Registered bars (written before the first score; a missed bar is recorded with its cause and never
moved). Plan: 00_photo_library_plan.md, phase P2a-0 exit bar items 1 to 4.

    fields     100 % of the capture fields ExifTool reports as present equal the served value,
               n >= MIN_FILES files over >= MIN_MODELS camera models; coordinates within
               COORD_TOL_DEG, times and offsets exact. A lone camera RAW is served as a photo (made
               from the JPEG inside it) and scored like any photo. A reference value the product's
               own rule reads as none (a position that is void, out of range or exactly 0,0, a
               0000-00-00 time) is absent in the reference too: the harness imports the rule.
               A RAW with no JPEG inside is an orphan by design (its ingest names it
               ``no_embedded_jpeg``): it is reported apart as ``not_served_by_design``, never
               scored, and counts toward n only when ``--ingest-run`` (the saved ingest report) or
               ``--run-id`` (the run status route) names it with that kind. A file whose picture the
               engine cannot decode (``undecodable_picture``) is reported the same way only when
               Pillow cannot decode that picture either (``library_picture_check.py``); a picture
               Pillow reads stays a failure of the bar.
    tracks    on every video fixture that has a track: point count, first fix and last fix equal
               the ExifTool reference (``-j -n -G3:4 -ee3 -a``: every fix of every sample, thinned
               by the registered rule of one point per second and the last; coordinates within
               COORD_TOL_DEG, time within FIX_TIME_TOL_S), and every served point is a recorded
               fix; the video's served capture time (UTC) is within VIDEO_TIME_TOL_S of the UTC
               of its own first fix. At least MIN_TRACK_VIDEOS fixtures.
    geotag     positions the product gives a photo from a GPX file equal ExifTool's ``-geotag``
               result on a temporary copy within GEOTAG_TOL_DEG; at least MIN_GEOTAG_PHOTOS photos.
               With ``--api-base`` the harness first geotags the cases' photos as a person does:
               ``POST {L}/tracks/{track_id}/geotag`` from the track the library holds for the GPX
               file beside the photos (a library scan stores it), over the photos with no position
               in the time window of the cases; then it reads the served positions.
    roundtrip  effective values library B serves for the files of an import folder (photos with the
               sidecars library A exported, loaded into a fresh library) equal the values library A
               serves for the same files, for every compared field and the keyword set; none of B's
               read values comes from a sidecar (the import is claims); the source folder of A is
               byte-identical to its manifest taken before the export; at least MIN_ROUNDTRIP_FILES.
               Steps and commands: library_roundtrip.py (select, export, stage).

A run below its minimum sample prints the bars and then "INSUFFICIENT SAMPLE" and exits 2: it never
scores. Served values come from a ``--served`` JSON dump (``{relative path: {"read": {...},
"effective": {...}, "track": [{"t_utc", "lat", "lon"}, ...]}}``) or from the API with ``--api-base``
and ``--project`` (see :class:`~scripts.bench.library_parity_api.ApiSource`, which finds each file's media id itself).
With ``--api-base`` the host folder behind the stack's source root is ``--source-root`` (default
``$OP_SOURCE_ROOT_HOST``); a named alias root needs ``--source-alias NAME=DIR``.

Precision: ExifTool's ``DateTimeOriginal`` has whole seconds and the product serves a sub-second part
when the file has one, so capture times (local and UTC) are compared at whole seconds; coordinates
keep their tolerance. The served wire names are ``latitude`` and ``longitude`` (the capture block's
``location``) and ``lat``/``lon`` on track points. Field names are those of the capture block
(the capture fields the items index carried) and of ``Track.points``
(05_p2a0_metadata.md section 6).

    library_metadata_parity.py fields --root DIR --served served.json --out result.json
    library_metadata_parity.py tracks --root DIR --served served.json
    library_metadata_parity.py geotag --root DIR --cases cases.json --served served.json
    library_metadata_parity.py roundtrip --before before.json --after after.json

The reference is run on the files in place (read only) except ``geotag``, which writes only to
temporary copies.

The reference must be the ExifTool the product runs: a tag can change meaning between versions (GoPro
``GPSSpeed`` is km/h from 13.04, and the stack has 13.25 where a host may have 12.76). ``--exiftool``
takes a command prefix and ``--exiftool-path-map HOST=CONTAINER`` the folders it sees under another
name, so the reference can run inside the stack:

    library_metadata_parity.py tracks --root /srv/media/clips \\
        --exiftool 'docker exec -i op-c4-api-1 exiftool' \\
        --exiftool-path-map /srv/media=/data/source ...

The ``fields`` row on the live stack (the stack's ExifTool, the saved ingest report of the same run;
the path map also turns the failures' stack paths into host paths):

    library_metadata_parity.py fields --root /srv/media/testset \\
        --api-base http://127.0.0.1:4703 --project gate-lib \\
        --source-root /srv/media --ingest-run ingest_run.json \\
        --exiftool 'docker exec -i op-c4-api-1 exiftool' \\
        --exiftool-path-map /srv/media=/data/source --out result.json

Every result holds ``exiftool_version`` (``exiftool -ver`` of the binary it used; ``null`` for
``roundtrip``, which runs none) and prints it before the score.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import shutil
import subprocess  # nosec B404  fixed argv, no shell
import sys
import tempfile
import xml.etree.ElementTree as ET  # nosec B405  parses ExifTool's own GPX output
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:  # `python -I` puts neither the cwd nor PYTHONPATH on the path
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import library_source_manifest as manifest
from scripts.bench.library_parity_api import (
    ApiParityError,
    ApiSource,
    SourceHosts,
    read_ingest_failures,
)
from scripts.bench.library_picture_check import verified_undecodable
from scripts.lib import api_auth
from scripts.validation.ch4_live_api import ApiError, LiveApi
from src.domain.capture_metadata import local_datetime, parse_location
from src.domain.raw_formats import RAW_SUFFIXES
from src.services.curation.ingest_models import ERROR_KIND_UNDECODABLE_PICTURE
from src.services.curation.raw_preview import NO_EMBEDDED_JPEG


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


logger = logging.getLogger('library_metadata_parity')

MIN_FILES = 2000
MIN_MODELS = 100
MIN_TRACK_VIDEOS = 10
MIN_GEOTAG_PHOTOS = 50
MIN_ROUNDTRIP_FILES = 50
FIELD_PARITY_BAR = 1.0
COORD_TOL_DEG = 1e-7
GEOTAG_TOL_DEG = 1e-6
VIDEO_TIME_TOL_S = 1.0
FIX_TIME_TOL_S = 0.001  # ExifTool prints a fix time to the millisecond or finer
EXIFTOOL_TIMEOUT_S = 600
GPX_FMT_DIRS = (
    Path('/usr/share/doc/libimage-exiftool-perl/fmt_files'),
    Path('/usr/share/doc/exiftool/fmt_files'),
)

# Fields compared as coordinates (all others are compared exactly).
COORD_FIELDS = ('lat', 'lon')
TIME_FIELDS = ('taken_local', 'taken_utc')
ROUNDTRIP_FIELDS = ('taken_local', 'offset_minutes', 'lat', 'lon', 'title', 'caption')

_TIME_RE = re.compile(r'^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(\.\d+)?')
_OFFSET_RE = re.compile(r'^([+-])(\d{2}):(\d{2})$')


class ParityError(RuntimeError):
    """A reference or input problem that stops the run (never scored around)."""


def bars_text(mode: str) -> str:
    """The registered bars and minimum samples of ``mode``, printed before any score."""
    lines = {
        'fields': f'fields: parity {FIELD_PARITY_BAR:.0%} of present fields, n >= {MIN_FILES} files over >= {MIN_MODELS} models, coordinates within {COORD_TOL_DEG} deg, times and offsets exact',
        'tracks': f'tracks: count, first and last fix equal (coordinates within {COORD_TOL_DEG} deg, time within {FIX_TIME_TOL_S} s), every point a recorded fix; video time within {VIDEO_TIME_TOL_S} s of its first fix; >= {MIN_TRACK_VIDEOS} videos',
        'geotag': f'geotag: positions within {GEOTAG_TOL_DEG} deg of ExifTool -geotag; >= {MIN_GEOTAG_PHOTOS} photos',
        'roundtrip': f'roundtrip: identical effective values ({", ".join(ROUNDTRIP_FIELDS)}) and keyword set in library B against library A; no read value of B from a sidecar; source checksums unchanged; >= {MIN_ROUNDTRIP_FILES} files',
    }
    return lines[mode]


# ---- reference (ExifTool) -------------------------------------------------------------------


@dataclass
class ExifToolRunner:
    """The ExifTool the reference runs: a command prefix (``exiftool``, or ``docker exec -i <container>
    exiftool`` to run the very binary the stack runs) and the host folders that the binary sees under
    another name. A tag can change meaning between ExifTool versions (GoPro ``GPSSpeed`` from 13.04),
    so a reference from another version than the product's is no reference."""

    argv: tuple[str, ...] = ('exiftool',)
    path_map: tuple[tuple[str, str], ...] = ()

    @classmethod
    def parse(cls, command: str | None, path_maps: Sequence[str]) -> ExifToolRunner:
        """``command`` split as a shell would (``None``: ``exiftool``); each path map is ``HOST=CONTAINER``."""
        argv = tuple(shlex.split(command)) if command else ('exiftool',)
        if not argv:
            raise ParityError('--exiftool is empty')
        pairs: list[tuple[str, str]] = []
        for item in path_maps:
            host, _, box = item.partition('=')
            if not host.rstrip('/') or not box.rstrip('/'):
                raise ParityError(f'--exiftool-path-map takes HOST=CONTAINER, not {item!r}')
            pairs.append((host.rstrip('/'), box.rstrip('/')))
        return cls(argv, tuple(pairs))

    @staticmethod
    def _swap(text: str, pairs: Sequence[tuple[str, str]]) -> str:
        """``text`` with the first folder of ``pairs`` it is, or is inside, replaced by its partner."""
        for old, new in pairs:
            if text == old or text.startswith(old + '/'):
                return new + text[len(old) :]
        return text

    def _to_container(self, arg: str) -> str:
        if arg.startswith('-') and '=' in arg:  # -geotag=FILE, -o=FILE
            name, _, value = arg.partition('=')
            return f'{name}={self._swap(value, self.path_map)}'
        return self._swap(arg, self.path_map)

    def command(self, args: Sequence[str]) -> list[str]:
        """The full argv for ``args``, host paths named as the binary sees them."""
        return [*self.argv, *map(self._to_container, args)]

    def to_host(self, path: str) -> str:
        """A path the binary printed, named as the host names it."""
        return self._swap(path, [(new, old) for old, new in self.path_map])


_runner = ExifToolRunner()


def use_exiftool(runner: ExifToolRunner) -> None:
    """Make ``runner`` the reference of this run (a command-line script's one setting): the run's
    one :data:`_runner` takes its command and path map."""
    _runner.argv, _runner.path_map = runner.argv, runner.path_map


def run_exiftool(args: list[str], *, env_tz_utc: bool = False) -> str:
    """Run the reference ExifTool with a fixed argv and a bounded wait; raise :class:`ParityError`
    on failure."""
    env = None
    if env_tz_utc:
        env = {**os.environ, 'TZ': 'UTC'}
    try:
        proc = subprocess.run(  # nosec B603 B607  fixed argv, no shell
            _runner.command(args),
            capture_output=True,
            text=True,
            timeout=EXIFTOOL_TIMEOUT_S,
            check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ParityError(f'exiftool did not run: {exc}') from exc
    if proc.returncode not in {0, 1} or (proc.returncode == 1 and not proc.stdout.strip()):
        raise ParityError(f'exiftool exit {proc.returncode}: {proc.stderr.strip()[:300]}')
    return proc.stdout


def read_tag_bytes(path: Path, tag: str) -> bytes:
    """The bytes of one binary tag (``Group:Tag``) of ``path`` as the reference ExifTool prints them
    with ``-b``; raise :class:`ParityError` when it prints nothing."""
    try:
        proc = subprocess.run(  # nosec B603 B607  fixed argv, no shell
            _runner.command(['-b', f'-{tag}', str(path)]),
            capture_output=True,
            timeout=EXIFTOOL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ParityError(f'exiftool did not run: {exc}') from exc
    if proc.returncode not in {0, 1} or not proc.stdout:
        raise ParityError(f'exiftool gave no {tag} of {path}: {proc.stderr.decode()[:300]}')
    return proc.stdout


def exiftool_version() -> str:
    """``exiftool -ver`` of the binary the reference runs, for the result."""
    return run_exiftool(['-ver']).strip()


def reference_json(paths: list[Path]) -> dict[str, dict[str, Any]]:
    """``exiftool -j -n -G1 -ee3`` over ``paths``, keyed by the path as given."""
    if not paths:
        return {}
    out = run_exiftool(['-j', '-n', '-G1', '-ee3', *map(str, paths)])
    rows = json.loads(out) if out.strip() else []
    return {_runner.to_host(row['SourceFile']): row for row in rows}


def _first(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if row.get(key) not in {None, ''}:
            return row[key]
    return None


def parse_exif_time(value: Any) -> str | None:
    """``2024:05:01 10:20:30`` to ``2024-05-01T10:20:30`` (sub-seconds kept); None if not a time."""
    m = _TIME_RE.match(str(value or ''))
    if not m:
        return None
    y, mo, d, h, mi, s, frac = m.groups()
    return f'{y}-{mo}-{d}T{h}:{mi}:{s}{frac or ""}'


def parse_offset_minutes(value: Any) -> int | None:
    """``+02:00`` to 120; None when not an offset."""
    m = _OFFSET_RE.match(str(value or ''))
    if not m:
        return None
    sign, hh, mm = m.groups()
    return (1 if sign == '+' else -1) * (int(hh) * 60 + int(mm))


def reference_fields(row: dict[str, Any]) -> dict[str, Any]:
    """The capture fields ExifTool reports as present in ``row``; absent fields are omitted.

    Capture time is ``DateTimeOriginal`` only (``ModifyDate`` is never capture time, 02 section on
    time); the UTC value exists only when an offset is known.

    A value the product's own rule reads as none is absent here too, by the same functions the
    product runs (:func:`~src.domain.capture_metadata.local_datetime`,
    :func:`~src.domain.capture_metadata.parse_location`): a camera's unset ``0000:00:00 00:00:00``,
    and a position that is flagged void, out of range or exactly (0, 0), with its altitude.
    """
    ref: dict[str, Any] = {}
    make = _first(row, 'IFD0:Make')
    model = _first(row, 'IFD0:Model')
    if make:
        ref['camera_make'] = str(make).strip()
    if model:
        ref['camera_model'] = str(model).strip()
    original = _first(row, 'ExifIFD:DateTimeOriginal')
    taken = parse_exif_time(original) if local_datetime(original) is not None else None
    if taken:
        taken = whole_seconds(taken)
        ref['taken_local'] = taken
        offset = parse_offset_minutes(_first(row, 'ExifIFD:OffsetTimeOriginal'))
        if offset is not None:
            ref['offset_minutes'] = offset
            local = datetime.fromisoformat(taken)
            ref['taken_utc'] = (local - timedelta(minutes=offset)).isoformat()
    if parse_location(row) is None:
        return ref
    lat, lon = _first(row, 'GPS:GPSLatitude'), _first(row, 'GPS:GPSLongitude')
    if isinstance(lat, int | float) and isinstance(lon, int | float):
        ref['lat'] = -abs(lat) if _first(row, 'GPS:GPSLatitudeRef') == 'S' else abs(lat)
        ref['lon'] = -abs(lon) if _first(row, 'GPS:GPSLongitudeRef') == 'W' else abs(lon)
    alt = _first(row, 'Composite:GPSAltitude')
    if isinstance(alt, int | float):
        ref['altitude_m'] = alt
    return ref


def served_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """Flatten the served ``read`` block (capture block names) to the compared keys."""
    block = dict(entry.get('read') or {})
    loc = block.pop('location', None) or {}
    if 'latitude' in loc and 'longitude' in loc:
        block['lat'], block['lon'] = loc['latitude'], loc['longitude']
    if loc.get('altitude_m') is not None:
        block['altitude_m'] = loc['altitude_m']
    for key in TIME_FIELDS:
        if isinstance(block.get(key), str):
            block[key] = whole_seconds(block[key])
    return block


def whole_seconds(value: str) -> str:
    """An ISO time cut to whole seconds, without a zone letter: the precision ExifTool's reference has."""
    return value.removesuffix('Z').split('.', 1)[0]


def _same(key: str, ref: Any, served: Any, tol: float) -> bool:
    if key in COORD_FIELDS:
        return bool(isinstance(served, int | float) and abs(float(served) - float(ref)) <= tol)
    if key == 'altitude_m':
        return bool(isinstance(served, int | float) and abs(float(served) - float(ref)) <= 1e-3)
    return bool(served == ref)


_RAW_FILE_TYPES = frozenset(s.removeprefix('.') for s in RAW_SUFFIXES)
_PICTURE_TAGS = frozenset({'PreviewImage', 'JpgFromRaw', 'OtherImage'})


def has_no_picture_inside(row: dict[str, Any]) -> bool:
    """Whether ExifTool reads the file as a camera RAW (by its content: a ``.TIF`` of a Phase One back
    is an ``IIQ``) that carries none of the JPEGs a lone RAW is made a photo from (``PreviewImage``,
    ``JpgFromRaw``, ``OtherImage``). The product does not serve such a file, by design: its ingest
    names it with the reason ``no_embedded_jpeg``."""
    if str(row.get('File:FileType', '')).lower() not in _RAW_FILE_TYPES:
        return False
    return not any(
        key.rsplit(':', 1)[-1] in _PICTURE_TAGS
        and str(value).startswith('(Binary data ')
        and not str(value).startswith('(Binary data 0 ')
        for key, value in row.items()
    )


def _failed_with(failures: Sequence[dict[str, Any]], kind: str) -> frozenset[str]:
    """The host paths of the failures of ``kind`` (``path``, ``error_kind``). A failure's path is the
    stack's (``/data/source/...``) with the file's fingerprint after a unit separator;
    ``--exiftool-path-map`` turns it into the host path the reference is keyed by."""
    return frozenset(
        _runner.to_host(str(f['path']).split('\x1f', 1)[0])
        for f in failures
        if f.get('error_kind') == kind
    )


def refused_no_picture(failures: Sequence[dict[str, Any]]) -> frozenset[str]:
    """The host paths of the files an ingest run refused with ``no_embedded_jpeg``."""
    return _failed_with(failures, NO_EMBEDDED_JPEG)


def refused_undecodable(
    failures: Sequence[dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    read_tag: Callable[[Path, str], bytes] = read_tag_bytes,
) -> frozenset[str]:
    """The host paths of the files an ingest run refused with ``undecodable_picture`` that a second
    decoder (Pillow) cannot read either (:mod:`scripts.bench.library_picture_check`). The product's
    word alone does not make a refusal by design: a picture Pillow decodes stays a failure of the bar."""
    named = sorted(_failed_with(failures, ERROR_KIND_UNDECODABLE_PICTURE))
    return verified_undecodable([Path(p) for p in named], reference, read_tag)


def compare_fields(
    reference: dict[str, dict[str, Any]],
    served: dict[str, dict[str, Any]],
    root: Path,
    refused: frozenset[str] = frozenset(),
    undecodable: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Field-by-field parity over every file the product is meant to serve; a present reference
    field with no served value fails. A lone camera RAW is served as a photo (made from the JPEG
    inside it, its fields read from the RAW itself), so it is compared like any photo.

    A RAW with no JPEG inside is an orphan by design (its ingest names it ``no_embedded_jpeg``) and
    never counts toward parity. It counts toward the sample (``files``, ``models``) only when it is
    ``verified``: ``refused`` holds the host paths the ingest run's failure list names with that kind
    (:func:`refused_no_picture`), so a RAW the product silently lost is not a sample. A file in
    ``refused`` is by design whatever the reference's tags say (ExifTool can list a picture that is
    no JPEG); a file only the reference's tags predict has no picture is ``unverified``: not in the
    sample, not scored.

    A file whose picture the engine cannot decode (``undecodable_picture``) is by design the same way
    only in ``undecodable``, the host paths :func:`refused_undecodable` verified with a second decoder."""
    checked = Counter[str]()
    failed = Counter[str]()
    not_served = Counter[str]()
    by_design = Counter[str]()
    served_checked = served_failed = 0
    mismatches: list[dict[str, Any]] = []
    models: set[str] = set()
    files = verified = verified_undecodable_files = 0
    unverified: list[str] = []
    for source, row in sorted(reference.items()):
        rel = Path(source).relative_to(root).as_posix()
        is_undecodable = source in undecodable and rel not in served
        is_refused = (source in refused and rel not in served) or is_undecodable
        no_picture = is_refused or has_no_picture_inside(row)
        if no_picture:
            by_design[Path(rel).suffix.lower() or '(none)'] += 1
            if not is_refused:
                unverified.append(rel)
                continue
        ref = reference_fields(row)
        files += 1
        verified += no_picture
        verified_undecodable_files += is_undecodable
        if 'camera_model' in ref:
            models.add(f'{ref.get("camera_make", "")}|{ref["camera_model"]}')
        if no_picture:
            continue
        if rel not in served:
            not_served[Path(rel).suffix.lower() or '(none)'] += 1
        got = served_fields(served[rel]) if rel in served else {}
        for key, want in ref.items():
            checked[key] += 1
            served_checked += rel in served
            if rel not in served or not _same(key, want, got.get(key), COORD_TOL_DEG):
                failed[key] += 1
                served_failed += rel in served
                if len(mismatches) < 200:
                    mismatches.append(
                        {'file': rel, 'field': key, 'reference': want, 'served': got.get(key)}
                    )
    total, bad = sum(checked.values()), sum(failed.values())
    return {
        'files': files,
        'reference_files': files - verified + sum(by_design.values()),
        'not_served_by_design': dict(by_design),
        'verified_no_embedded_jpeg': verified - verified_undecodable_files,
        'verified_undecodable': verified_undecodable_files,
        'unverified_no_picture': unverified[:50],
        'unverified_no_picture_total': len(unverified),
        'models': len(models),
        'fields_checked': total,
        'fields_failed': bad,
        'parity': (total - bad) / total if total else 0.0,
        # The bar counts every file the reference reads; this is what the product gets right of
        # the files it serves, so a missing photo and a wrong value are told apart.
        'not_served_files': dict(not_served),
        'parity_of_served_files': (served_checked - served_failed) / served_checked
        if served_checked
        else 0.0,
        'per_field_failed': dict(failed),
        'mismatches': mismatches,
    }


# ---- tracks -----------------------------------------------------------------------------------


def find_gpx_fmt(explicit: Path | None) -> Path:
    """ExifTool's own ``gpx.fmt`` (the reference named by the bar), from ``--gpx-fmt`` or its docs dir."""
    for cand in [explicit] if explicit else [d / 'gpx.fmt' for d in GPX_FMT_DIRS]:
        if cand and cand.is_file():
            return cand
    raise ParityError(
        'gpx.fmt not found: pass --gpx-fmt (the pinned release tarball has fmt_files/gpx.fmt; the images install only the script and lib/)'
    )


def parse_gpx(text: str) -> list[dict[str, Any]]:
    """Track points ``{t_utc, lat, lon}`` of a GPX 1.0 document, in file order."""
    if '<trkpt' not in text:
        return []
    root = ET.fromstring(text)  # nosec B314  ExifTool's own output
    points = []
    for el in root.iter():
        if not el.tag.endswith('trkpt'):
            continue
        t = next((c.text for c in el if c.tag.endswith('time')), None)
        points.append(
            {
                't_utc': (t or '').removesuffix('Z'),
                'lat': float(el.get('lat', 'nan')),
                'lon': float(el.get('lon', 'nan')),
            }
        )
    return points


_DOC_KEY = re.compile(r'^Doc(\d+)(?::Copy(\d+))?:(\w+)$')
_NO_COPY = sys.maxsize  # the last value a sample holds of a tag has no copy number
_CELL = 1e-6  # fixes are looked up by the cell of this size around the position


def embedded_documents(row: dict[str, Any]) -> dict[int, dict[str, list[Any]]]:
    """The ``-G3:4`` keys of ``-ee3 -a`` (``Doc2:Copy5:GPSLatitude``) as ``{sample: {tag: values in
    file order}}``: a sample holds several values of a tag, the copy numbers ascending and the
    unnumbered one last (https://exiftool.org/exiftool_pod.html, ``-a`` and ``-G``)."""
    found: dict[int, dict[str, list[tuple[int, Any]]]] = {}
    for key, value in row.items():
        m = _DOC_KEY.match(key)
        if m:
            copy = int(m[2]) if m[2] else _NO_COPY
            found.setdefault(int(m[1]), {}).setdefault(m[3], []).append((copy, value))
    return {
        doc: {tag: [v for _, v in sorted(vals, key=lambda c: c[0])] for tag, vals in tags.items()}
        for doc, tags in found.items()
    }


def sample_fixes(tags: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """The fixes one GPMF sample recorded: GPS5 holds about 18 of them (18 Hz), GPSU is the UTC time
    of the first (https://github.com/gopro/gpmf-parser README), so fix i of n is ``i x duration / n``
    later unless the sample carries a time for every fix. A position of (0, 0) is no position."""
    lat, lon = tags.get('GPSLatitude', []), tags.get('GPSLongitude', [])
    times = [
        datetime.fromisoformat(t) for t in map(parse_exif_time, tags.get('GPSDateTime', [])) if t
    ]
    count = min(len(lat), len(lon))
    if not count or not times:
        return []
    duration = float((tags.get('SampleDuration') or [0])[0])
    return [
        {
            't': times[i]
            if len(times) >= count
            else times[0] + timedelta(seconds=duration * i / count),
            'lat': float(lat[i]),
            'lon': float(lon[i]),
        }
        for i in range(count)
        if lat[i] or lon[i]
    ]


def thin_per_second(fixes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The registered thinning (plan 05, section 2.2): the first fix of each second, then the last."""
    kept: list[dict[str, Any]] = []
    second = None
    for fix in fixes:
        if fix['t'].replace(microsecond=0) != second:
            second = fix['t'].replace(microsecond=0)
            kept.append(fix)
    if fixes and kept[-1] is not fixes[-1]:
        kept.append(fixes[-1])
    return kept


_MIN_LOCK_MODE = 2  # GPSF: 0 no lock, 2 a 2D lock, 3 a 3D lock


def locked_fixes(docs: dict[int, dict[str, list[Any]]]) -> list[dict[str, Any]]:
    """The fixes of the samples recorded with a satellite lock. ``GPSMeasureMode`` is GoPro's GPSF
    (0 no lock, 2 or 3 a lock: https://github.com/gopro/gpmf-parser README); it is sticky
    metadata, so a sample without it keeps the last value an earlier sample gave, and a clip that
    never gives one (no such tag in the format) keeps every fix."""
    mode: float | None = None
    fixes: list[dict[str, Any]] = []
    for _, tags in sorted(docs.items()):
        own = [m for m in tags.get('GPSMeasureMode', []) if m is not None]
        if own:
            mode = float(own[-1])
        if mode is None or mode >= _MIN_LOCK_MODE:
            fixes.extend(sample_fixes(tags))
    return fixes


def reference_fixes(path: Path) -> list[dict[str, Any]]:
    """Every fix the file recorded with a lock, in time order: ``exiftool -j -n -G3:4 -ee3 -a``
    per sample.

    ``-p gpx.fmt -ee3`` is no reference for a fix: without ``-a`` ExifTool gives each sample's LAST
    position under its FIRST fix's time, and the file's own atom position as an untimed first point.
    """
    out = run_exiftool(
        [
            *('-j', '-n', '-G3:4', '-ee3', '-a'),
            *('-SampleDuration', '-GPSDateTime', '-GPSLatitude', '-GPSLongitude'),
            '-GPSMeasureMode',
            str(path),
        ]
    )
    rows = json.loads(out) if out.strip() else []
    docs = embedded_documents(rows[0]) if rows else {}
    return sorted(locked_fixes(docs), key=lambda fix: fix['t'])


def stored_points(fixes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``fixes`` thinned to the points the library stores, in the served point names."""
    return [
        {'t_utc': fix['t'].isoformat(), 'lat': fix['lat'], 'lon': fix['lon']}
        for fix in thin_per_second(fixes)
    ]


def _moment(text: str) -> datetime:
    return datetime.fromisoformat(text.removesuffix('Z'))


def _fix_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return bool(
        abs(a['lat'] - b['lat']) <= COORD_TOL_DEG
        and abs(a['lon'] - b['lon']) <= COORD_TOL_DEG
        and abs((_moment(a['t_utc']) - _moment(b['t_utc'])).total_seconds()) <= FIX_TIME_TOL_S
    )


def _cells(fixes: list[dict[str, Any]]) -> set[tuple[int, int]]:
    return {(round(f['lat'] / _CELL), round(f['lon'] / _CELL)) for f in fixes}


def _is_recorded(point: dict[str, Any], cells: set[tuple[int, int]]) -> bool:
    """Whether a recorded fix lies within COORD_TOL_DEG of ``point`` (the cell and its neighbours)."""
    a, b = round(point['lat'] / _CELL), round(point['lon'] / _CELL)
    return any((a + da, b + db) in cells for da in (-1, 0, 1) for db in (-1, 0, 1))


def compare_track(
    ref: list[dict[str, Any]], got: list[dict[str, Any]], recorded: list[dict[str, Any]]
) -> list[str]:
    """Reasons the served track differs from the reference (empty list: equal). ``recorded`` holds
    every fix of the file: a served point must be one of them, never a made-up position."""
    problems = []
    if len(ref) != len(got):
        problems.append(f'count {len(got)} != reference {len(ref)}')
    if ref and got and not _fix_equal(ref[0], got[0]):
        problems.append('first fix differs')
    if ref and got and not _fix_equal(ref[-1], got[-1]):
        problems.append('last fix differs')
    cells = _cells(recorded)
    problems += [
        f'point {i} is no recorded fix' for i, p in enumerate(got) if not _is_recorded(p, cells)
    ]
    return problems


def video_time_problem(entry: dict[str, Any], ref: list[dict[str, Any]]) -> str | None:
    """The served UTC capture time of a video against the UTC of its own first fix."""
    taken = served_fields(entry).get('taken_utc')
    if not ref:
        return None
    if not taken:
        return 'no served UTC capture time'
    delta = abs((datetime.fromisoformat(taken) - _moment(ref[0]['t_utc'])).total_seconds())
    return None if delta <= VIDEO_TIME_TOL_S else f'capture time {delta:.1f} s from its first fix'


def score_tracks(
    videos: list[Path], root: Path, served: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Count, first and last fix and the capture-time agreement over every video with a track."""
    failures: list[dict[str, Any]] = []
    with_track = 0
    for video in videos:
        recorded = reference_fixes(video)
        ref = stored_points(recorded)
        if not ref:
            continue
        with_track += 1
        rel = video.relative_to(root).as_posix()
        entry = served.get(rel, {})
        problems = compare_track(ref, entry.get('track') or [], recorded)
        time_problem = video_time_problem(entry, ref)
        if time_problem:
            problems.append(time_problem)
        if problems:
            failures.append({'file': rel, 'problems': problems})
    return {'videos_with_track': with_track, 'failed': len(failures), 'failures': failures}


# ---- geotag -----------------------------------------------------------------------------------


def reference_geotag(photo: Path, gpx: Path, geosync_s: int) -> dict[str, float] | None:
    """Position ExifTool's ``-geotag`` gives a temporary copy of ``photo`` (the original is untouched)."""
    if _runner.path_map:
        raise ParityError(
            'geotag runs ExifTool on a temporary host copy of the photo, which a binary in '
            'another filesystem cannot see: leave out --exiftool-path-map (the host ExifTool, or a '
            'command that runs on the host, is the reference of this mode)'
        )
    with tempfile.TemporaryDirectory(prefix='geotag_ref_') as tmp:
        copy = Path(tmp) / photo.name
        shutil.copy2(photo, copy)
        args = [f'-geotag={gpx}', '-overwrite_original', '-q']
        if geosync_s:
            args.insert(1, f'-geosync={geosync_s:+d}')
        run_exiftool([*args, str(copy)], env_tz_utc=True)
        row = reference_json([copy])[str(copy)]
    ref = reference_fields(row)
    return {'lat': ref['lat'], 'lon': ref['lon']} if 'lat' in ref else None


def score_geotag(
    cases: list[dict[str, Any]], root: Path, served: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """``cases`` rows: ``{"file", "gpx", "geosync_s"?}``; the served position is the effective one."""
    failures = []
    for case in cases:
        photo = root / case['file']
        want = reference_geotag(photo, Path(case['gpx']), int(case.get('geosync_s', 0)))
        loc = (served.get(case['file'], {}).get('effective') or {}).get('location') or {}
        ok = (want is None and not loc) or (
            want is not None
            and 'latitude' in loc
            and abs(loc['latitude'] - want['lat']) <= GEOTAG_TOL_DEG
            and abs(loc['longitude'] - want['lon']) <= GEOTAG_TOL_DEG
        )
        if not ok:
            failures.append({'file': case['file'], 'reference': want, 'served': loc or None})
    return {'photos': len(cases), 'failed': len(failures), 'failures': failures}


# ---- roundtrip --------------------------------------------------------------------------------


def _effective(entry: dict[str, Any]) -> dict[str, Any]:
    eff = dict(entry.get('effective') or {})
    loc = eff.pop('location', None) or {}
    eff.update({'lat': loc['latitude'], 'lon': loc['longitude']} if 'latitude' in loc else {})
    eff['keywords'] = sorted(eff.get('keywords') or [])
    return eff


def _differs(key: str, a: Any, b: Any) -> bool:
    """Whether a compared field differs; a coordinate has the sidecar's own precision (8 decimals)."""
    if key in COORD_FIELDS and isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) > COORD_TOL_DEG
    return bool(a != b)


def score_roundtrip(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Effective values of every file in library A and in library B after it imported A's exported
    sidecars. B's own read values must not come from a sidecar: an import is claims, not a read."""
    failures = []
    for rel, entry in sorted(before.items()):
        a, b = _effective(entry), _effective(after.get(rel, {}))
        diff = [k for k in (*ROUNDTRIP_FIELDS, 'keywords') if _differs(k, a.get(k), b.get(k))]
        if (after.get(rel, {}).get('read') or {}).get('time_source') == 'sidecar':
            diff.append('read_from_sidecar')
        if diff:
            failures.append({'file': rel, 'fields': diff})
    return {'files': len(before), 'failed': len(failures), 'failures': failures}


def roundtrip_served(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """What library A serves for the files of ``--files`` under ``--root`` and what library B serves
    for the same relative paths under ``--after-root``, or the two ``--before``/``--after`` dumps."""
    if args.before and args.after:
        return _load(args.before), _load(args.after)
    needed = (
        args.api_base,
        args.project,
        args.root,
        args.files,
        args.after_project,
        args.after_root,
    )
    if not all(needed) or not args.source_root:
        raise ParityError(
            'roundtrip takes --before and --after, or --api-base --project --root --files '
            '--after-project --after-root and --source-root'
        )
    hosts = SourceHosts(args.source_root, SourceHosts.parse_aliases(args.source_alias))
    wanted = sorted(_load(args.files))
    served_a = ApiSource.connect(
        args.api_base,
        args.project,
        [],
        hosts,
        args.root.resolve(),
        headers=api_auth.headers_for(args.api_base, args),
    ).photos()
    served_b = ApiSource.connect(
        args.api_base,
        args.after_project,
        [],
        hosts,
        args.after_root.resolve(),
        headers=api_auth.headers_for(args.api_base, args),
    ).photos()
    if gone := [rel for rel in wanted if rel not in served_a]:
        raise ParityError(
            f'library {args.project} does not serve {len(gone)} files, e.g. {gone[:3]}'
        )
    return {rel: served_a[rel] for rel in wanted}, served_b


def source_changes(args: argparse.Namespace) -> list[str]:
    """What changed under ``--root`` since ``--manifest-before`` (the sources are never written)."""
    if not args.manifest_before:
        return []
    return manifest.diff(_load(args.manifest_before), manifest.snapshot(args.root.resolve()))


# ---- command line -------------------------------------------------------------------------------


VIDEO_EXT = frozenset({'.mp4', '.mov', '.m4v', '.insv', '.avi', '.mts'})


def list_files(root: Path, videos: bool) -> list[Path]:
    return sorted(
        p
        for p in root.rglob('*')
        if p.is_file() and (p.suffix.lower() in VIDEO_EXT) == videos and p.name != 'MANIFEST.json'
    )


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def apply_cases(source: ApiSource, cases: list[dict[str, Any]]) -> int:
    """Geotag the case photos the way a person does, from the track the library holds for the GPX
    file beside them, over the time window of the cases; returns the photos placed."""
    if any('time_utc' not in case for case in cases):
        raise ParityError(
            'the cases carry no time_utc: build them again with library_geotag_cases.py'
        )
    times = [case['time_utc'].removesuffix('Z') for case in cases]
    names = sorted({Path(case['gpx']).name for case in cases})
    return sum(source.apply_gpx_geotag(name, min(times), max(times)) for name in names)


def _served(
    args: argparse.Namespace, videos: bool = False, cases: list[dict[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    if args.served:
        served: dict[str, dict[str, Any]] = _load(args.served)
        return served
    if args.api_base and args.project:
        root = args.root.resolve()
        local = [p.relative_to(root).as_posix() for p in list_files(root, videos)]
        if not args.source_root:
            raise ParityError(
                'give --source-root (or set OP_SOURCE_ROOT_HOST): the host folder of the stack'
            )
        hosts = SourceHosts(args.source_root, SourceHosts.parse_aliases(args.source_alias))
        source = ApiSource.connect(
            args.api_base,
            args.project,
            local,
            hosts,
            root,
            headers=api_auth.headers_for(args.api_base, args),
        )
        if cases is not None:
            print(f'geotag applied from the library tracks: {apply_cases(source, cases)} placed')
        served = source.videos() if videos else source.photos()
        print(
            f'served files under --root: {len(served)}; left out (outside --root): {source.left_out}'
        )
        return served
    raise ParityError('give --served, or --api-base with --project')


def ingest_failures(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The failures of the ingest run that made the library: from the saved run JSON
    (``--ingest-run``, the report of ``ch4_load_library.py``) or from the run status route
    (``--run-id`` with ``--api-base`` and ``--project``); none when neither is given, and then no
    RAW without a picture can be verified."""
    if args.ingest_run and args.run_id:
        raise ParityError('give --ingest-run or --run-id, not both')
    if args.ingest_run:
        saved = _load(args.ingest_run)
        failures = saved.get('failures') if isinstance(saved, dict) else None
        if not isinstance(failures, list):
            raise ParityError(f'{args.ingest_run} holds no "failures" list')
        if saved.get('failures_total', len(failures)) > len(failures):
            raise ParityError(
                f'{args.ingest_run} holds {len(failures)} of {saved["failures_total"]} failures'
            )
        return failures
    if args.run_id:
        if not (args.api_base and args.project):
            raise ParityError('--run-id needs --api-base and --project')
        return read_ingest_failures(
            LiveApi(args.api_base, headers=api_auth.headers_for(args.api_base, args)),
            args.project,
            args.run_id,
        )
    return []


def run(args: argparse.Namespace) -> int:
    """Print the bars, then the score; exit 0 on pass, 1 on a missed bar, 2 on a short sample."""
    print(bars_text(args.mode))
    version = None if args.mode == 'roundtrip' else exiftool_version()
    if version is not None:
        print(f'reference: exiftool {version} ({shlex.join(_runner.argv)})')
    if args.mode == 'roundtrip':
        res = score_roundtrip(*roundtrip_served(args))
        res['source_changes'] = source_changes(args)
        short = res['files'] < MIN_ROUNDTRIP_FILES
        ok = res['failed'] == 0 and not res['source_changes']
    elif args.mode == 'fields':
        root = args.root.resolve()
        failures = ingest_failures(args)
        reference = reference_json(list_files(root, False))
        res = compare_fields(
            reference,
            _served(args),
            root,
            refused_no_picture(failures),
            refused_undecodable(failures, reference),
        )
        short = res['files'] < MIN_FILES or res['models'] < MIN_MODELS
        ok = res['parity'] >= FIELD_PARITY_BAR
    elif args.mode == 'tracks':
        root = args.root.resolve()
        res = score_tracks(list_files(root, True), root, _served(args, videos=True))
        short, ok = res['videos_with_track'] < MIN_TRACK_VIDEOS, res['failed'] == 0
    else:
        root = args.root.resolve()
        cases = _load(args.cases)
        res = score_geotag(cases, root, _served(args, cases=cases))
        short, ok = res['photos'] < MIN_GEOTAG_PHOTOS, res['failed'] == 0
    res['exiftool_version'] = version
    if args.out:
        args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    long_lists = {'mismatches', 'failures', 'unverified_no_picture'}
    summary = {k: v for k, v in res.items() if k not in long_lists}
    print(json.dumps(summary, sort_keys=True))
    if short:
        print('INSUFFICIENT SAMPLE: below the registered minimum, not scored')
        return 2
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('mode', choices=['fields', 'tracks', 'geotag', 'roundtrip'])
    p.add_argument('--root', type=Path)
    p.add_argument('--served', type=Path)
    p.add_argument('--api-base')
    api_auth.add_api_key_argument(p)
    p.add_argument('--project')
    p.add_argument(
        '--source-root',
        type=Path,
        default=Path(os.environ['OP_SOURCE_ROOT_HOST'])
        if os.environ.get('OP_SOURCE_ROOT_HOST')
        else None,
        help='with --api-base: the host folder the stack mounts as its source root (default $OP_SOURCE_ROOT_HOST)',
    )
    p.add_argument(
        '--source-alias',
        action='append',
        default=[],
        metavar='NAME=DIR',
        help='with --api-base: the host folder of a named source root alias (repeatable)',
    )
    p.add_argument(
        '--exiftool',
        help='the reference ExifTool as a command prefix (default "exiftool"), for example '
        '"docker exec -i op-c4-api-1 exiftool" to run the binary the stack runs',
    )
    p.add_argument(
        '--exiftool-path-map',
        action='append',
        default=[],
        metavar='HOST=CONTAINER',
        help='a host folder the --exiftool binary sees under another name (repeatable); '
        'not for geotag, which reads temporary host copies',
    )
    p.add_argument(
        '--ingest-run',
        type=Path,
        help='fields: the saved report of the ingest run that made the library (its "failures" '
        'list); a RAW with no picture inside counts toward n only when it is named there with '
        'the kind no_embedded_jpeg',
    )
    p.add_argument(
        '--run-id',
        help='fields: the same, read from the run status route of --api-base --project',
    )
    p.add_argument('--cases', type=Path, help='geotag: JSON [{"file", "gpx", "geosync_s"?}]')
    p.add_argument('--before', type=Path, help='roundtrip: library A served dump (offline form)')
    p.add_argument('--after', type=Path, help='roundtrip: library B served dump (offline form)')
    p.add_argument('--files', type=Path, help='roundtrip: {relative path: image id} of library A')
    p.add_argument('--after-project', help='roundtrip: library B, the fresh library of the import')
    p.add_argument('--after-root', type=Path, help='roundtrip: the import folder library B holds')
    p.add_argument(
        '--manifest-before',
        type=Path,
        help='roundtrip: library_source_manifest snapshot of --root taken before the export',
    )
    p.add_argument('--out', type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode != 'roundtrip' and args.root is None:  # roundtrip's offline form needs no folder
        print('--root is required', file=sys.stderr)
        return 2
    try:
        use_exiftool(ExifToolRunner.parse(args.exiftool, args.exiftool_path_map))
        return run(args)
    except (ParityError, ApiParityError, ApiError) as exc:
        logger.error('%s', exc)
        return 2


if __name__ == '__main__':
    sys.exit(main())
