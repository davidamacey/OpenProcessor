#!/usr/bin/env python3
"""Build the 500,000-photo real-EXIF base set (lane L-S0) from MIRFLICKR-1M.

Source and terms (https://press.liacs.nl/mirflickr/mirdownload.html, read 2026-11-20): one million
Flickr images under Creative Commons licences (credits in the licence metafile), usable for
benchmarking. The page offers the pictures only as thumbnails (``thumbs*.zip``, about 2.8 GB for
all 1M) and EXIF, tags and licences as separate metafiles (``exif.zip`` about 0.84 GB,
``license.zip`` about 0.42 GB). The thumbnails carry no EXIF, so the capture time and position the
source distributes are written into the local copy ("metadata-restored EXIF") and the manifest
records that per file. Everything stays local; nothing here is committed except this script.

Steps (all resumable, every network read has a timeout, the build loop has a wall-clock bound):

    fetch_library_base.py fetch --out <dir>
    fetch_library_base.py check --out <dir>
    fetch_library_base.py probe --out ...     # first lines of each metafile, to confirm the formats

``fetch`` downloads the archives, selects photos that have both a capture time and a licence record
(lowest id first, ``--count`` of them), extracts them to ``images/<id // 10000>/<id>.jpg``, restores
the EXIF and appends one JSON line per file to ``manifest.jsonl``. A cut-off run restarts where it
stopped. It exits 2 (and writes nothing more) when fewer than ``--count`` photos qualify: the card
says to stop and report then.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import struct
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.datasets._common import FetchError, download, sha256_file


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fetch_library_base')

BASE_URL = 'http://press.liacs.nl/mirflickr/mirflickr1m.v3b'
THUMB_ARCHIVES = ('thumbs1-33.zip', 'thumbs34-66.zip', 'thumbs67-100.zip')
EXIF_ARCHIVE = 'exif.zip'
LICENSE_ARCHIVE = 'license.zip'
DEFAULT_COUNT = 500_000
DEFAULT_MIN_FREE_GB = 20.0
SOURCE_NAME = 'MIRFLICKR-1M v3b'

_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825
_TAG_DATETIME_ORIGINAL = 0x9003
_APP1 = 0xE1

_ID_RE = re.compile(r'(\d+)')
_CAPTURE_RE = re.compile(
    r'(?<!\d)((?:19|20)\d{2})[:\-/](\d{2})[:\-/](\d{2})[ T](\d{2}):(\d{2}):(\d{2})'
)
_CAPTURE_KEY_RE = re.compile(r'date\W*(?:and\W*)?time\W*original|datetimeoriginal', re.IGNORECASE)
_LICENSE_RE = re.compile(r'creativecommons\.org/licenses/([a-z\-]+)/(\d+(?:\.\d+)?)', re.IGNORECASE)
_DMS_RE = re.compile(
    r'(-?\d+(?:\.\d+)?)\s*(?:deg|°|\s)\s*(?:(\d+(?:\.\d+)?)\s*[\'\u2019\u2032m]?\s*)?(?:(\d+(?:\.\d+)?)\s*(?:"|”|″|s)?)?'
)

MANIFEST_NAME = 'manifest.jsonl'


class SourceShortfallError(FetchError):
    """Fewer photos than requested carry a capture time and a licence record."""


def member_id(name: str) -> int | None:
    """The photo id in an archive member name (``exif123.txt``, ``thumbs/0/123.jpg``), or None."""
    base = name.rsplit('/', 1)[-1]
    found = _ID_RE.findall(base)
    return int(found[-1]) if found else None


def _parse_dms(value: str, ref: str | None) -> float | None:
    """A coordinate as decimal degrees from ``47 deg 36' 12.3" N`` or ``47.6034``; None if unreadable."""
    text = value.strip()
    match = _DMS_RE.match(text)
    if match is None:
        return None
    degrees = float(match.group(1))
    minutes = float(match.group(2)) if match.group(2) else 0.0
    seconds = float(match.group(3)) if match.group(3) else 0.0
    out = abs(degrees) + minutes / 60 + seconds / 3600
    if degrees < 0 or (ref or text[-1:]).upper() in {'S', 'W'}:
        out = -out
    return out


def _split_line(line: str) -> tuple[str, str] | None:
    for sep in ('\t', ':', '='):
        if sep in line:
            key, _, value = line.partition(sep)
            if key.strip():
                return key.strip(), value.strip()
    return None


def parse_exif_text(text: str) -> dict[str, Any]:
    """Capture time (``YYYY-MM-DDTHH:MM:SS``) and position out of one per-photo EXIF text file.

    Lines are ``Tag<sep>value`` with a tab, colon or equals sign. Returns only what is present:
    keys ``capture_time``, ``lat``, ``lon``.
    """
    fields: dict[str, str] = {}
    lines = text.splitlines()
    if lines and lines[0].startswith('-'):
        # real MIRFLICKR format: "-Tag" on one line, its value on the next
        text = '\n'.join(f'{lines[i][1:]}\t{lines[i + 1]}' for i in range(0, len(lines) - 1, 2))
    for line in text.splitlines():
        pair = _split_line(line)
        if pair is None:
            continue
        key, value = pair
        # "Date/Time Original: 2008:05:01 10:11:12" splits on the first colon: re-join the time.
        if _CAPTURE_KEY_RE.fullmatch(key.replace(' ', '')) or _CAPTURE_KEY_RE.search(key):
            fields['capture'] = value
        else:
            fields[key.replace(' ', '').lower()] = value
    out: dict[str, Any] = {}
    stamp = _CAPTURE_RE.search(fields.get('capture', ''))
    if stamp is None:
        stamp = next(
            (
                m
                for m in (
                    _CAPTURE_RE.search(line)
                    for line in text.splitlines()
                    if _CAPTURE_KEY_RE.search(line)
                )
                if m
            ),
            None,
        )
    if stamp is not None:
        y, mo, d, h, mi, s = stamp.groups()
        if (
            1 <= int(mo) <= 12
            and 1 <= int(d) <= 31
            and int(h) < 24
            and int(mi) < 60
            and int(s) < 61
        ):
            out['capture_time'] = f'{y}-{mo}-{d}T{h}:{mi}:{s}'
    lat = (
        _parse_dms(fields['gpslatitude'], fields.get('gpslatituderef'))
        if 'gpslatitude' in fields
        else None
    )
    lon = (
        _parse_dms(fields['gpslongitude'], fields.get('gpslongituderef'))
        if 'gpslongitude' in fields
        else None
    )
    if lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180:
        out['lat'], out['lon'] = lat, lon
    return out


def parse_license_text(text: str) -> str | None:
    """A short licence name such as ``CC BY-NC 2.0`` from a per-photo licence file, or None."""
    match = _LICENSE_RE.search(text)
    if match is None:
        return None
    return f'CC {match.group(1).upper()} {match.group(2)}'


def _read_zip_texts(path: Path, parse: Callable[[str], Any]) -> tuple[dict[int, Any], int]:
    """Parsed non-empty results by photo id, and the number of files read."""
    out: dict[int, Any] = {}
    total = 0
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            pid = member_id(info.filename)
            if pid is None:
                continue
            total += 1
            parsed = parse(zf.read(info).decode('utf-8', errors='replace'))
            if parsed:
                out[pid] = parsed
    return out, total


def load_metadata(exif_zip: Path, license_zip: Path) -> dict[int, dict[str, Any]]:
    """Per photo id: the EXIF fields and the licence, for photos that have a capture time and a licence."""
    exif, n_exif = _read_zip_texts(exif_zip, parse_exif_text)
    licences, _ = _read_zip_texts(license_zip, parse_license_text)
    if n_exif and not any('capture_time' in v for v in exif.values()):
        raise FetchError(
            f'{exif_zip}: no capture time in any of {n_exif} files; the format is not the one the parser reads (run probe)'
        )
    return {
        pid: {**e, 'license': licences[pid]}
        for pid, e in exif.items()
        if pid > 0 and 'capture_time' in e and pid in licences
    }


def select_ids(meta: dict[int, dict[str, Any]], count: int) -> list[int]:
    """The ``count`` lowest ids that qualify; raises when fewer do."""
    ids = sorted(meta)
    if len(ids) < count:
        raise SourceShortfallError(
            f'only {len(ids)} photos have a capture time and a licence record, {count} wanted'
        )
    return ids[:count]


def _jpeg_has_capture_time(path: Path) -> bool:
    with Image.open(path) as im:
        return _TAG_DATETIME_ORIGINAL in im.getexif().get_ifd(_EXIF_IFD)


def _dms(value: float) -> tuple[float, float, float]:
    value = abs(value)
    deg = int(value)
    minutes = int((value - deg) * 60)
    return float(deg), float(minutes), round(((value - deg) * 60 - minutes) * 60, 4)


def restore_exif(data: bytes, fields: dict[str, Any]) -> bytes:
    """``data`` (a JPEG) with an Exif APP1 segment carrying the source's capture time and position.

    Inserted straight after SOI, any existing Exif segment dropped; the compressed image data is
    not touched, so no re-encoding loss.
    """
    if data[:2] != b'\xff\xd8':
        raise FetchError('not a JPEG: no SOI marker')
    exif = Image.Exif()
    stamp = fields['capture_time'].replace('T', ' ').replace('-', ':', 2)
    exif.get_ifd(_EXIF_IFD)[_TAG_DATETIME_ORIGINAL] = stamp
    if 'lat' in fields and 'lon' in fields:
        gps = exif.get_ifd(_GPS_IFD)
        gps[1] = 'N' if fields['lat'] >= 0 else 'S'
        gps[2] = _dms(fields['lat'])
        gps[3] = 'E' if fields['lon'] >= 0 else 'W'
        gps[4] = _dms(fields['lon'])
    payload = exif.tobytes()  # Pillow includes the "Exif\0\0" header
    segment = b'\xff' + bytes([_APP1]) + struct.pack('>H', len(payload) + 2) + payload
    return data[:2] + segment + _strip_exif_segments(data[2:])


def _strip_exif_segments(body: bytes) -> bytes:
    """``body`` (JPEG after SOI) without leading APPn Exif segments."""
    pos = 0
    kept = bytearray()
    while pos + 4 <= len(body) and body[pos] == 0xFF and 0xE0 <= body[pos + 1] <= 0xEF:
        length = struct.unpack('>H', body[pos + 2 : pos + 4])[0]
        segment = body[pos : pos + 2 + length]
        if not (body[pos + 1] == _APP1 and segment[4:10] == b'Exif\x00\x00'):
            kept += segment
        pos += 2 + length
    return bytes(kept) + body[pos:]


def _load_manifest(path: Path, images_root: Path) -> dict[int, dict[str, Any]]:
    """Done entries; a torn last line or an entry whose file is gone is dropped (redone)."""
    done: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return done
    good = []
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            break
        if (images_root.parent / entry['path']).is_file():
            good.append(line)
            done[entry['id']] = entry
    path.write_text(''.join(f'{x}\n' for x in good), encoding='utf-8')
    return done


def _entry(
    pid: int, rel: str, data: bytes, fields: dict[str, Any], source: str, restored: bool
) -> dict[str, Any]:
    return {
        'id': pid,
        'path': rel,
        'bytes': len(data),
        'sha256': hashlib.sha256(data).hexdigest(),
        'license': fields['license'],
        'capture_time': fields['capture_time'],
        'lat': fields.get('lat'),
        'lon': fields.get('lon'),
        'exif_source': 'metadata-restored' if restored else 'embedded',
        'source': f'{SOURCE_NAME} {source}',
    }


def build(
    out: Path,
    thumb_zips: list[Path],
    meta: dict[int, dict[str, Any]],
    ids: list[int],
    *,
    max_seconds: float,
) -> bool:
    """Extract and restore the selected photos; True when every id is done, False on the time bound."""
    deadline = time.monotonic() + max_seconds
    images_root = out / 'images'
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST_NAME
    done = _load_manifest(manifest_path, images_root)
    wanted = set(ids) - set(done)
    logger.info('%d of %d already done, %d to do', len(done), len(ids), len(wanted))
    with manifest_path.open('a', encoding='utf-8') as manifest:
        for zpath in thumb_zips:
            if not wanted:
                break
            with zipfile.ZipFile(zpath) as zf:
                for info in zf.infolist():
                    pid = member_id(info.filename) if not info.is_dir() else None
                    if pid not in wanted:
                        continue
                    if time.monotonic() > deadline:
                        return False
                    rel = f'images/{pid // 10000}/{pid}.jpg'
                    dest = out / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    data = zf.read(info)
                    restored = False
                    part = dest.with_suffix('.part')
                    part.write_bytes(data)
                    if not _jpeg_has_capture_time(part):
                        data = restore_exif(data, meta[pid])
                        part.write_bytes(data)
                        restored = True
                    part.replace(dest)
                    manifest.write(
                        json.dumps(
                            _entry(pid, rel, data, meta[pid], zpath.name, restored), sort_keys=True
                        )
                        + '\n'
                    )
                    manifest.flush()
                    wanted.discard(pid)
    if wanted:
        raise FetchError(
            f'{len(wanted)} selected photos are in none of the thumbnail archives (first: {min(wanted)})'
        )
    return True


def fetch_archives(
    base_url: str,
    archives: Path,
    fetcher: Callable[..., Path] = download,
) -> tuple[list[Path], Path, Path]:
    """Download the metafiles and thumbnail archives (skipped when already complete on disk)."""
    exif = fetcher(f'{base_url}/{EXIF_ARCHIVE}', archives / EXIF_ARCHIVE)
    lic = fetcher(f'{base_url}/{LICENSE_ARCHIVE}', archives / LICENSE_ARCHIVE)
    thumbs = [fetcher(f'{base_url}/{name}', archives / name) for name in THUMB_ARCHIVES]
    return thumbs, exif, lic


def check_disk(out: Path, min_free_gb: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 1e9
    if free < min_free_gb:
        raise FetchError(
            f'{free:.1f} GB free at {out}, {min_free_gb} GB needed (archives about 4.1 GB plus the extracted set)'
        )


def summarize(manifest_path: Path) -> dict[str, Any]:
    """Counts for the ``check`` line: files, capture-time share, position share, years, restored share."""
    rows = (
        [json.loads(x) for x in manifest_path.read_text(encoding='utf-8').splitlines()]
        if manifest_path.is_file()
        else []
    )
    n = len(rows)
    years = Counter(r['capture_time'][:4] for r in rows if r.get('capture_time'))
    return {
        'count': n,
        'capture_time_share': sum(1 for r in rows if r.get('capture_time')) / n if n else 0.0,
        'position_share': sum(
            1 for r in rows if r.get('lat') is not None and r.get('lon') is not None
        )
        / n
        if n
        else 0.0,
        'restored_share': sum(1 for r in rows if r.get('exif_source') == 'metadata-restored') / n
        if n
        else 0.0,
        'years': sorted(years),
        'per_year': dict(sorted(years.items())),
    }


def format_summary(s: dict[str, Any]) -> str:
    years = f'{s["years"][0]}-{s["years"][-1]} ({len(s["years"])} years)' if s['years'] else 'none'
    return (
        f'count={s["count"]} capture_time={s["capture_time_share"]:.1%} position={s["position_share"]:.1%} '
        f'restored={s["restored_share"]:.1%} years={years}'
    )


def _probe(archive: Path, lines: int = 12) -> Iterator[str]:
    with zipfile.ZipFile(archive) as zf:
        names = [i for i in zf.infolist() if not i.is_dir()][:2]
        for info in names:
            yield f'== {archive.name}:{info.filename} ({info.file_size} bytes)'
            yield from zf.read(info)[:2000].decode('utf-8', errors='replace').splitlines()[:lines]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('command', choices=('fetch', 'check', 'probe'))
    parser.add_argument('--out', type=Path, required=True, help='local directory of the set')
    parser.add_argument('--count', type=int, default=DEFAULT_COUNT)
    parser.add_argument('--base-url', default=BASE_URL)
    parser.add_argument('--min-free-gb', type=float, default=DEFAULT_MIN_FREE_GB)
    parser.add_argument(
        '--max-seconds',
        type=float,
        default=6 * 3600,
        help='wall-clock bound of the build loop; rerun to resume',
    )
    args = parser.parse_args(argv)
    archives = args.out / '_archives'
    if args.command == 'check':
        print(format_summary(summarize(args.out / MANIFEST_NAME)))
        return 0
    if args.command == 'probe':
        for name in (EXIF_ARCHIVE, LICENSE_ARCHIVE):
            path = download(f'{args.base_url}/{name}', archives / name)
            print('\n'.join(_probe(path)))
        return 0
    try:
        check_disk(args.out, args.min_free_gb)
        thumbs, exif, lic = fetch_archives(args.base_url, archives)
        meta = load_metadata(exif, lic)
        ids = select_ids(meta, args.count)
        finished = build(args.out, thumbs, meta, ids, max_seconds=args.max_seconds)
    except SourceShortfallError as exc:
        logger.error('%s: stop and report (the card names the second source)', exc)
        return 2
    except FetchError as exc:
        logger.error('%s', exc)
        return 1
    print(format_summary(summarize(args.out / MANIFEST_NAME)))
    if not finished:
        logger.warning('time bound reached; rerun the same command to resume')
        return 3
    (args.out / 'SHA256SUMS').write_text(
        ''.join(
            f'{r["sha256"]}  {r["path"]}\n'
            for r in sorted(
                (
                    json.loads(x)
                    for x in (args.out / MANIFEST_NAME).read_text(encoding='utf-8').splitlines()
                ),
                key=lambda r: r['path'],
            )
        ),
        encoding='utf-8',
    )
    logger.info('identity (sha256 of SHA256SUMS): %s', sha256_file(args.out / 'SHA256SUMS'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
