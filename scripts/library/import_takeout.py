#!/usr/bin/env python3
"""Bring a Google Photos Takeout into a library: the dates, albums, favourites, descriptions and places.

Runs outside the product (Google's format changes), against the product's own routes: the photos go in
through ``POST /ingest/upload`` (bytes, in batches, from any machine), then the details go in batches to
``POST .../library/imports/takeout/batch``.
Running it again changes nothing; a field you changed in the product since is kept.

    python -m scripts.library.import_takeout --project holiday --folder /data/takeout/Takeout
    python -m scripts.library.import_takeout --project holiday --zips /data/takeout-zips \\
        --unpack-to /data/takeout-unpacked          # several archives, unpacked into one tree first
    python -m scripts.library.import_takeout --project holiday --folder ... --dry-run   # pair and report only

``--folder`` is the unpacked export (``Takeout`` or the ``Google Photos`` folder inside it); the script reads the
files and uploads them, so the folder need not be visible to the API. A photo that sits in several album folders
is read once and uploaded once.

What it reads (research note RN9c, docs/research/import_takeout_immich.md): ``photoTakenTime`` (never
``creationTime``), ``geoDataExif`` then ``geoData``, ``description``, ``favorited``, ``archived`` (when stated, true or false), ``trashed``
and ``title`` (to pair), and an album folder's ``metadata.json`` title. Nothing else. A folder named like
``Photos from 2019`` is a year, not an album (pass ``--year-pattern`` for another language); ``Trash``,
``Bin`` and ``Locked Folder`` are skipped. Videos and the video half of a Live Photo are counted, not imported.

Exit codes: 0 done, 1 something failed (the report says what), 2 a bad option, 3 a missing precondition.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import contextlib

from scripts.lib import api_auth
from scripts.library import _import_common as common, _takeout_pairing as pairing
from scripts.library._import_common import EXIT_BAD_OPTION, EXIT_FAILED, EXIT_PRECONDITION
from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

SOURCE = 'takeout'
INGEST_SOURCE = 'takeout-import'
DEFAULT_YEAR_PATTERN = r'^Photos from \d{4}$'
SKIPPED_FOLDERS = frozenset({'Trash', 'Bin', 'Locked Folder'})
PLAIN_FOLDERS = frozenset({'Archive'})
"""Folders that hold photos but are no album (a photo's ``archived`` flag is read from its metadata)."""
VIDEO_EXTENSIONS = frozenset({'.mp4', '.mov', '.m4v', '.avi', '.mkv', '.3gp', '.webm', '.mpg'})
ALBUM_FILE = 'metadata.json'
ARCHIVE_NAME = re.compile(r'^(?P<stem>takeout-\d{8}T\d{6}Z)-(?P<n>\d{3})\.zip$')
DEFAULT_MAX_UNPACKED_BYTES = 2 * 10**12
"""The most an export may unpack to unless ``--max-unpacked-gb`` says otherwise (decimal, 2 TB)."""
MAX_JSON_BYTES = 1_000_000
"""A metadata file is a few hundred bytes; a bigger one is not read."""


@dataclass
class Copy:
    """One file of the export, in one folder."""

    relpath: str
    folder: str
    album: str | None
    """The album folder's name, or ``None`` for a year or plain folder."""
    path: Path | None = None
    sidecar: dict[str, Any] | None = None
    rule: str | None = None
    image_id: str | None = None


@dataclass
class Photo:
    """Every copy of one photo's content, found by the id the product gave the first copy."""

    image_id: str
    copies: list[Copy] = field(default_factory=list)


# --- the archives -------------------------------------------------------------------------------


def _check_archives(found: list[Path], root: Path) -> tuple[int, list[str]]:
    """Read every member of every archive without extracting: the bytes they hold, and what is wrong
    (an archive that is no zip, a member that would land outside ``root``)."""
    total = 0
    for archive in found:
        try:
            with zipfile.ZipFile(archive) as bundle:
                members = bundle.infolist()
        except (zipfile.BadZipFile, OSError) as exc:
            return total, [f'{archive.name}: not a readable zip archive ({exc})']
        for member in members:
            if not (root / member.filename).resolve().is_relative_to(root):
                return total, [f'{archive.name}: {member.filename} would leave the folder']
            total += member.file_size
    return total, []


def _free_bytes(dest: Path) -> int:
    probe = dest
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free


def unpack_archives(
    zips: Path, dest: Path, max_bytes: int = DEFAULT_MAX_UNPACKED_BYTES
) -> list[str]:
    """Unpack every archive of one Takeout export into ``dest`` (a new, empty folder); the problems found.

    An export is split over ``takeout-<time>-001.zip``, ``-002``, ...: the numbers must run from 001 with no
    gap, else an archive is missing and nothing is unpacked. Every member of every archive is checked before
    the first is extracted: a member that would land outside ``dest`` (zip slip) or an archive that is no zip
    refuses the whole export, and so does a total uncompressed size over ``max_bytes`` or over the free disk
    (Python ``zipfile``, "Decompression pitfalls")."""
    found = sorted(p for p in zips.iterdir() if ARCHIVE_NAME.match(p.name))
    if not found:
        return [f'no takeout-<time>-NNN.zip archive in {zips}']
    stems = {ARCHIVE_NAME.match(p.name)['stem'] for p in found}  # type: ignore[index]
    numbers = sorted(int(ARCHIVE_NAME.match(p.name)['n']) for p in found)  # type: ignore[index]
    if len(stems) != 1:
        return [f'archives of more than one export in {zips}: {sorted(stems)}']
    if numbers != list(range(1, len(numbers) + 1)):
        return [f'an archive is missing: found numbers {numbers}, expected 1 to {len(numbers)}']
    if dest.exists() and any(dest.iterdir()):
        return [f'{dest} is not empty: unpack into a new folder']
    root = dest.resolve()
    total, problems = _check_archives(found, root)
    if problems:
        return problems
    if total > max_bytes:
        return [
            f'the export unpacks to {total:,} bytes, over the cap of {max_bytes:,} (--max-unpacked-gb)'
        ]
    free = _free_bytes(root)
    if total > free:
        return [f'the export unpacks to {total:,} bytes and {root} has {free:,} bytes free']
    dest.mkdir(parents=True, exist_ok=True)
    for archive in found:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)
    return []


# --- the tree -----------------------------------------------------------------------------------


def library_root(folder: Path) -> Path | None:
    """The folder that holds the year and album folders, or ``None`` when it cannot be told.

    ``folder`` may be that folder itself, the ``Takeout`` folder, or the folder that holds ``Takeout``. In
    ``Takeout`` the photos' folder is named for the account's language (``Google Photos``, ``Google Fotos``):
    the one folder it holds, or the one named ``Google Photos`` when the export holds more products."""
    current = folder / 'Takeout' if (folder / 'Takeout').is_dir() else folder
    if current.name != 'Takeout':
        return current
    dirs = sorted(p for p in current.iterdir() if p.is_dir())
    if len(dirs) == 1:
        return dirs[0]
    named = [d for d in dirs if d.name == 'Google Photos']
    return named[0] if named else None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            return None
        body = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def album_title(folder: Path) -> str:
    """An album's title: its ``metadata.json``, else the folder's name."""
    body = _read_json(folder / ALBUM_FILE)
    title = None if body is None else body.get('title')
    return title.strip() if isinstance(title, str) and title.strip() else folder.name


def walk(
    root: Path, year: re.Pattern[str], report: common.Report
) -> Iterator[tuple[Path, str | None, list[str], list[str]]]:
    """``(folder, album, media names, metadata names)`` of every folder to read; skipped ones are counted."""
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name in SKIPPED_FOLDERS:
            report.count('folders skipped (trash)')
            continue
        is_album = not (year.match(folder.name) or folder.name in PLAIN_FOLDERS)
        names = sorted(p.name for p in folder.iterdir() if p.is_file())
        jsons = [n for n in names if n.endswith('.json') and n != ALBUM_FILE]
        medias, other = [], 0
        for name in names:
            suffix = PurePosixPath(name).suffix.lower()
            if name in jsons or name == ALBUM_FILE:
                continue
            if suffix in VIDEO_EXTENSIONS:
                report.count('videos not imported')
            elif suffix in DEFAULT_EXTENSIONS:
                medias.append(name)
            else:
                other += 1
        if other:
            report.count('other files ignored', other)
        yield folder, album_title(folder) if is_album else None, medias, jsons


def pair_folder(
    folder: Path, medias: Sequence[str], jsons: Sequence[str], report: common.Report
) -> dict[str, tuple[dict[str, Any] | None, str | None]]:
    """Each media file's metadata (read) and the rule that found it; the unpaired are reported."""
    cache: dict[str, dict[str, Any] | None] = {}

    def read(name: str) -> dict[str, Any] | None:
        if name not in cache:
            cache[name] = _read_json(folder / name)
        return cache[name]

    def title_of(name: str) -> str | None:
        body = read(name)
        title = None if body is None else body.get('title')
        return title if isinstance(title, str) else None

    answers: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
    used: set[str] = set()
    for media in medias:
        found = pairing.pair(media, medias, jsons, title_of)
        if found.sidecar is None:
            report.count(f'photos with no metadata file ({found.reason})')
            report.note('no metadata file', f'{folder.name}/{media}: {found.reason}')
            answers[media] = (None, None)
            continue
        used.add(found.sidecar)
        report.count(f'paired by rule {found.rule}')
        answers[media] = (read(found.sidecar), found.rule)
    for name in jsons:
        if name not in used:
            report.count('metadata files with no photo')
    return answers


# --- what a photo says --------------------------------------------------------------------------


def _timestamp(body: dict[str, Any], key: str) -> int | None:
    value = body.get(key)
    raw = value.get('timestamp') if isinstance(value, dict) else None
    try:
        return int(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _position(body: dict[str, Any], key: str) -> tuple[float, float, float | None] | None:
    block = body.get(key)
    if not isinstance(block, dict):
        return None
    try:
        lat, lon = float(block['latitude']), float(block['longitude'])
    except (KeyError, TypeError, ValueError):
        return None
    if (lat, lon) == (0.0, 0.0) or abs(lat) > 90 or abs(lon) > 180:  # all zero is "no location"
        return None
    altitude = block.get('altitude')
    return lat, lon, float(altitude) if isinstance(altitude, int | float) else None


def item_fields(body: dict[str, Any]) -> dict[str, Any]:
    """The wire fields one metadata file gives; only what RN9c lists, a flag only when it is true."""
    out: dict[str, Any] = {}
    taken = _timestamp(body, 'photoTakenTime')
    if taken is not None:
        with contextlib.suppress(OverflowError, OSError, ValueError):
            out['taken_utc'] = dt.datetime.fromtimestamp(taken, dt.UTC).strftime(
                '%Y-%m-%dT%H:%M:%SZ'
            )
    camera = _position(body, 'geoDataExif')
    place = camera or _position(body, 'geoData')
    if place is not None:
        out.update(latitude=place[0], longitude=place[1], place_is_estimate=camera is None)
        if place[2] is not None:
            out['altitude_m'] = place[2]
    text = body.get('description')
    if isinstance(text, str) and text.strip():
        out['description'] = text.strip()[:5000]
    for flag, name in (('favorited', 'favourite'), ('archived', 'archived')):
        if isinstance(
            body.get(flag), bool
        ):  # absent is "not stated"; an explicit false is a decision
            out[name] = body[flag]
    return out


def build_items(
    photos: dict[str, Photo], albums: dict[str, str], report: common.Report
) -> list[dict[str, Any]]:
    """Album items first, then one photo item per content: the year folder's copy speaks for it, and the
    albums are the union of the folders where a copy occurs."""
    items = [
        {'subject_kind': 'album', 'source_ref': ref, 'title': title}
        for ref, title in sorted(albums.items())
    ]
    for photo in sorted(photos.values(), key=lambda p: p.copies[0].relpath):
        first = next((c for c in photo.copies if c.album is None), photo.copies[0])
        bodies = [c.sidecar for c in photo.copies if c.sidecar is not None]
        body = first.sidecar if first.sidecar is not None else (bodies[0] if bodies else None)
        if any(b.get('trashed') is True for b in bodies):
            report.count('photos in the trash, skipped')
            continue
        if len({json.dumps(item_fields(b), sort_keys=True) for b in bodies}) > 1:
            report.note('copies that disagree', f'{first.relpath}: the year folder copy was used')
        item: dict[str, Any] = {
            'source_ref': first.relpath,
            'image_id': photo.image_id,
            **({} if body is None else item_fields(body)),
        }
        refs = sorted({f'album:{c.album}' for c in photo.copies if c.album is not None})
        if refs:
            item['albums'] = refs
        items.append(item)
    return items


# --- the run ------------------------------------------------------------------------------------


def collect(
    api: common.ImportApi | None, root: Path, year: re.Pattern[str], report: common.Report
) -> tuple[dict[str, Photo], dict[str, str]]:
    """Pair every file, upload them (unless ``api`` is None: a dry run) and group the copies by content."""
    copies: list[Copy] = []
    albums: dict[str, str] = {}
    for folder, album, medias, jsons in walk(root, year, report):
        if album is not None:
            albums[f'album:{folder.name}'] = album
        answers = pair_folder(folder, medias, jsons, report)
        for media in medias:
            body, rule = answers[media]
            report.count('photo files')
            copies.append(
                Copy(
                    f'{folder.name}/{media}',
                    folder.name,
                    folder.name if album else None,
                    folder / media,
                    body,
                    rule,
                )
            )
    photos: dict[str, Photo] = {}
    outcomes = (
        {}
        if api is None
        else common.ingest_files(
            api, [(c.relpath, c.path) for c in copies if c.path], INGEST_SOURCE
        )
    )
    for copy in copies:
        image_id, why = outcomes.get(copy.relpath, (copy.relpath, None))
        if image_id is None:
            report.count('ingest failed')
            report.note('ingest failed', f'{copy.relpath}: {why}')
            continue
        photos.setdefault(image_id, Photo(image_id)).copies.append(copy)
    report.count('photos (distinct content)', len(photos))
    return photos, albums


def import_library(
    api: common.ImportApi | None, root: Path, year: re.Pattern[str], report: common.Report
) -> tuple[dict[str, Photo], list[dict[str, Any]], bool]:
    """One run over the Google Photos folder ``root``: ingest, pair, send. The answer is the photos by
    image id, the items sent and whether every batch went (``True`` too on a dry run, ``api`` None)."""
    photos, albums = collect(api, root, year, report)
    items = build_items(photos, albums, report)
    sent = True if api is None else common.send_batches(api, SOURCE, items, report)
    return photos, items, sent


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--project', required=True, help='the library project slug')
    parser.add_argument('--folder', type=Path, help='the unpacked Takeout folder')
    parser.add_argument('--zips', type=Path, help='a folder of takeout-<time>-NNN.zip archives')
    parser.add_argument('--unpack-to', type=Path, help='a new, empty folder for --zips')
    parser.add_argument(
        '--max-unpacked-gb',
        type=float,
        default=DEFAULT_MAX_UNPACKED_BYTES / 10**9,
        help='the most --zips may unpack to',
    )
    parser.add_argument('--api-base', default='http://localhost:4603', help='the API address')
    api_auth.add_api_key_argument(parser)
    parser.add_argument(
        '--year-pattern', default=DEFAULT_YEAR_PATTERN, help='folders that are years, not albums'
    )
    parser.add_argument('--report', type=Path, help='write the report as JSON here')
    parser.add_argument('--timeout', type=float, default=120.0, help='seconds for one API call')
    parser.add_argument(
        '--dry-run', action='store_true', help='pair and report; ingest and send nothing'
    )
    return parser


def run(
    argv: list[str] | None = None,
    *,
    api_factory: Callable[[str, str, float], common.ImportApi] | None = None,
) -> int:
    args = _parser().parse_args(argv)
    report = common.Report()
    folder = args.folder
    if args.zips is not None:
        if args.unpack_to is None:
            return common.fail('--zips needs --unpack-to', EXIT_BAD_OPTION)
        problems = unpack_archives(args.zips, args.unpack_to, int(args.max_unpacked_gb * 10**9))
        if problems:
            return common.fail('\n'.join(problems), EXIT_PRECONDITION)
        folder = args.unpack_to
    if folder is None or not folder.is_dir():
        return common.fail('--folder (or --zips) must name a folder that exists', EXIT_BAD_OPTION)
    try:
        year = re.compile(args.year_pattern)
    except re.error as exc:
        return common.fail(f'--year-pattern is not a regular expression: {exc}', EXIT_BAD_OPTION)
    root = library_root(folder)
    if root is None:
        return common.fail(
            'Takeout holds several folders and none is Google Photos: pass --folder it',
            EXIT_PRECONDITION,
        )
    api: common.ImportApi | None = None
    if not args.dry_run:
        make = api_factory or common.http_api_factory(args)
        api = make(args.api_base, args.project, args.timeout)
    try:
        _photos, _items, sent = import_library(api, root, year, report)
    except common.UploadError as exc:
        return common.fail(str(exc), EXIT_PRECONDITION)
    print(report.render())
    if args.report is not None:
        report.write(args.report)
    failed = bool(report.counts.get('ingest failed') or report.counts.get('refused') or not sent)
    return EXIT_FAILED if failed else 0


if __name__ == '__main__':
    raise SystemExit(run())
