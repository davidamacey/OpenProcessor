#!/usr/bin/env python3
"""Bring an iCloud Photos data copy, or a Mac library exported by osxphotos, into a library.

Runs outside the product (Apple's files change without notice), against the product's own routes and the shared
import parts of ``scripts/library/_import_common.py``: the photos go in through ``POST /ingest/upload``, then the
details go in batches to ``POST .../library/imports/apple_photos/batch``. Running it again changes nothing; a
field you changed in the product since is kept. It never logs in to an Apple service.

    python -m scripts.library.import_apple --project holiday --icloud /data/icloud-parts
    python -m scripts.library.import_apple --project holiday --icloud /data/icloud-zips \\
        --unpack-to /data/icloud-unpacked          # ZIP parts, unpacked one by one first
    python -m scripts.library.import_apple --project holiday --osxphotos /data/photos-export
    python -m scripts.library.import_apple --project holiday --icloud ... --dry-run   # pair and report only

``--icloud`` is the data copy the person downloads from Apple (privacy.apple.com): a folder of ZIP parts
(``iCloud Photos Part 1 of 12.zip``), a folder of unpacked parts, or one part. Each part is read alone: a
``Photo Details*.csv`` row pairs only with the file of its own part that has the same ``imgName``, because the
same name repeats across parts for different photos.

What it reads (research note RN11, docs/research/import_apple_photos.md; Apple publishes no layout, the note
labels each name with its source): ``imgName``, ``favorite`` (``yes`` only), ``hidden``, ``deleted``,
``originalCreationDate`` (``Thursday August 29,2013 7:08 AM GMT``, GMT only; any other form is reported, never
guessed) and, from an ``Albums`` folder, a CSV whose header has ``imgName``. Hidden photos are skipped and counted;
``--include-hidden`` brings them in as archived. Deleted photos are always skipped and counted. Memories, views
and Apple's checksum are not imported. Every column, date or file it did not understand is in the report.

``--osxphotos`` is a folder written on the person's own Mac by ``osxphotos export <dir> --sidecar xmp
--favorite-rating --directory "{folder_album}"`` (osxphotos 0.78, MIT; the script never opens a Photos library
database and never reads the JSON sidecar). It reads each photo's ``<name>.jpg.xmp`` (or ``<name>.xmp``):
``dc:description``, ``xmp:CreateDate`` (ISO 8601; a zone makes it an instant), ``exif:GPSLatitude`` and
``GPSLongitude`` (XMP degrees and minutes) and ``xmp:Rating`` (5 is a favourite, anything else says nothing). A
folder is an album (nested folders: the last name is the title; ``_``, the name osxphotos gives a photo in no
album, is none). Keywords and named people are counted, not imported: the import has no field for keywords, and
a named person comes in through face regions only. Both options may be given: the sources add up where they
agree, and a field they disagree on is left out and reported.

Exit codes: 0 done, 1 something failed (the report says what), 2 a bad option, 3 a missing precondition.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth
from scripts.library import _apple_pairing as pairing, _import_common as common
from scripts.library._import_common import EXIT_BAD_OPTION, EXIT_FAILED, EXIT_PRECONDITION
from scripts.library.import_takeout import DEFAULT_MAX_UNPACKED_BYTES, _check_archives, _free_bytes
from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS, VIDEO_EXTENSIONS
from src.services.curation.dataset_import.safe_xml import parse_xml_bytes


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SOURCE = 'apple_photos'
INGEST_SOURCE = 'apple-import'
NOTE = 'docs/research/import_apple_photos.md'
PHOTOS_DIR, ALBUMS_DIR, MEMORIES_DIR = 'Photos', 'Albums', 'Memories'
DETAILS_FILE = re.compile(r'^Photo Details.*\.csv$', re.IGNORECASE)
COPY_SUFFIX = re.compile(r' \(\d+\)(?=\.zip$)')
"""A re-downloaded part is named ``... Part 3 of 12 (1).zip``."""
MAX_DEPTH = 3
"""How far below a part's folder a ``Photos`` or ``Albums`` folder is looked for (a ZIP may add a top folder)."""
NEEDS_UNPACK = 'ZIP parts need --unpack-to, a new folder to unpack them into'
DESCRIPTION_MAX = 5000
XMP_SUFFIX = '.xmp'
MAX_XMP_BYTES = 1_000_000
"""A sidecar is a few hundred bytes; a bigger one is not read."""
UNFILED_FOLDER = '_'
"""What osxphotos puts in a template for a photo with no album (its documented default for a missing value)."""
FAVOURITE_RATING = 5
RDF = '{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
NS_DC, NS_XMP = 'http://purl.org/dc/elements/1.1/', 'http://ns.adobe.com/xap/1.0/'
NS_EXIF, NS_IPTC_EXT = (
    'http://ns.adobe.com/exif/1.0/',
    'http://iptc.org/std/Iptc4xmpExt/2008-02-29/',
)
_ISO_TIME = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?$')
_COORD = re.compile(
    r'^(?P<deg>\d{1,3}),(?P<min>\d{1,2}(?:\.\d+)?)(?:,(?P<sec>\d{1,2}(?:\.\d+)?))?(?P<hemi>[NSEW])$'
)
FIELD_KEYS = ('taken_utc', 'taken_local', 'favourite', 'archived', 'description', 'place')


@dataclass
class Entry:
    """One file to upload and what its source says about it (``fields`` holds only stated values)."""

    ref: str
    path: Path
    fields: dict[str, Any] = field(default_factory=dict)
    albums: set[str] = field(default_factory=set)


# --- the parts ----------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _distinct_zips(zips: list[Path], report: common.Report) -> list[Path]:
    """One zip per part: a ``(1)`` copy with the bytes of the original is the same part."""
    keep: dict[str, list[tuple[Path, str]]] = {}
    for path in sorted(zips, key=lambda p: (bool(COPY_SUFFIX.search(p.name)), p.name)):
        digest = _sha256(path)
        group = keep.setdefault(COPY_SUFFIX.sub('', path.name), [])
        if any(d == digest for _p, d in group):
            report.count('duplicate archive copies ignored')
            continue
        group.append((path, digest))
    return [p for group in keep.values() for p, _d in group]


def _unpack(zips: list[Path], dest: Path, max_bytes: int) -> tuple[dict[str, Path], list[str]]:
    """Unpack each zip into its own folder under ``dest``; every member of every zip is checked first."""
    if dest.exists() and any(dest.iterdir()):
        return {}, [f'{dest} is not empty: unpack into a new folder']
    root = dest.resolve()
    total = 0
    for archive in zips:
        size, problems = _check_archives([archive], root / archive.stem)
        if problems:
            return {}, problems
        total += size
    if total > max_bytes:
        return {}, [
            f'the copy unpacks to {total:,} bytes, over the cap of {max_bytes:,} (--max-unpacked-gb)'
        ]
    free = _free_bytes(root)
    if total > free:
        return {}, [f'the copy unpacks to {total:,} bytes and {root} has {free:,} bytes free']
    parts: dict[str, Path] = {}
    for archive in zips:
        parts[archive.stem] = root / archive.stem
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root / archive.stem)
    return parts, []


def _dirs_named(root: Path, name: str, depth: int = MAX_DEPTH) -> Iterator[Path]:
    """Folders called ``name`` at most ``depth`` levels below ``root``, in name order."""
    try:
        children = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return
    for child in children:
        if child.name == name:
            yield child
        elif depth > 1:
            yield from _dirs_named(child, name, depth - 1)


def find_parts(
    source: Path, unpack_to: Path | None, max_bytes: int, report: common.Report
) -> tuple[dict[str, Path], list[str]]:
    """``{part name: folder}`` of a data copy, and what stops the run. ``source`` is a ZIP, a folder of ZIPs, a
    folder of unpacked parts, or one unpacked part."""
    if source.is_file():
        zips = [source] if source.suffix.lower() == '.zip' else []
    else:
        zips = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == '.zip')
    parts: dict[str, Path] = {}
    if zips:
        if unpack_to is None:
            return {}, [NEEDS_UNPACK]
        unpacked, problems = _unpack(_distinct_zips(zips, report), unpack_to, max_bytes)
        if problems:
            return {}, problems
        parts.update(unpacked)
    if source.is_dir():
        if (source / PHOTOS_DIR).is_dir():
            parts[source.name] = source
        else:
            parts.update(
                {
                    p.name: p
                    for p in sorted(source.iterdir())
                    if p.is_dir() and next(_dirs_named(p, PHOTOS_DIR), None) is not None
                }
            )
    if not parts:
        return {}, [f'no part of an iCloud Photos data copy (a folder with Photos/) in {source}']
    return parts, []


# --- one part -----------------------------------------------------------------------------------


def _kind(name: str) -> str:
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in DEFAULT_EXTENSIONS:
        return 'image'
    return 'video' if suffix in VIDEO_EXTENSIONS else 'other'


def _claims(
    row: pairing.DetailRow, include_hidden: bool, report: common.Report
) -> dict[str, Any] | None:
    """The fields a row states, or ``None`` when the photo is not to come in (deleted, hidden, unreadable)."""
    if row.deleted is not False:
        report.count(
            'deleted photos not brought in'
            if row.deleted
            else 'photos with an unreadable deleted flag, skipped'
        )
        return None
    claims: dict[str, Any] = {}
    if row.hidden is None:
        report.count('photos with an unreadable hidden flag, skipped')
        return None
    if row.hidden:
        if not include_hidden:
            report.count('hidden photos not brought in')
            return None
        report.count('hidden photos brought in as archived')
        claims['archived'] = True
    if row.taken_utc is not None:
        claims['taken_utc'] = row.taken_utc
    if row.favourite:  # a "no" is "not stated": it never overwrites a person's favourite
        claims['favourite'] = True
    return claims


def _read_details(
    name: str, photo_dirs: list[Path], report: common.Report
) -> list[pairing.DetailRow] | None:
    rows: list[pairing.DetailRow] = []
    for folder in photo_dirs:
        for path in sorted(
            p for p in folder.iterdir() if p.is_file() and DETAILS_FILE.match(p.name)
        ):
            details = pairing.read_details(path)
            where = f'{name}/{path.relative_to(folder.parent)}'
            for column in details.unknown_columns:
                report.note('columns not recognised', f'{where}: {column}')
            for line in details.problems:
                report.note('values not read', f'{name}/{line}')
            if details.missing_columns:
                report.note(
                    'parts not read', f'{where}: no column {", ".join(details.missing_columns)}'
                )
                return None
            rows.extend(details.rows)
    if not rows and not any(DETAILS_FILE.match(p.name) for d in photo_dirs for p in d.iterdir()):
        report.note('parts not read', f'{name}: no Photo Details CSV')
        return None
    return rows


def _albums(
    name: str, root: Path, by_name: dict[str, Entry], report: common.Report
) -> dict[str, str]:
    """Albums named by a CSV that has an ``imgName`` column; any other layout is reported, not read."""
    titles: dict[str, str] = {}
    for folder in _dirs_named(root, ALBUMS_DIR):
        for path in sorted(p for p in folder.iterdir() if p.suffix.lower() == '.csv'):
            members, header = pairing.read_album_members(path)
            if members is None:
                report.note(
                    'album files not read',
                    f'{name}/{path.name}: header {header}, no {pairing.NAME_COLUMN} column',
                )
                continue
            ref = f'album:{path.stem}'
            titles[ref] = path.stem
            for member in members:
                if member in by_name:
                    by_name[member].albums.add(ref)
                else:
                    report.count('album members with no photo in the part')
    for folder in _dirs_named(root, MEMORIES_DIR):
        report.count('memories files not read', sum(1 for p in folder.iterdir() if p.is_file()))
    return titles


def read_part(
    name: str, root: Path, include_hidden: bool, report: common.Report
) -> tuple[list[Entry], dict[str, str]]:
    """The files of one part to upload with their claims, and the albums the part names."""
    photo_dirs = list(_dirs_named(root, PHOTOS_DIR))
    rows = _read_details(name, photo_dirs, report) if photo_dirs else None
    if rows is None:
        if not photo_dirs:
            report.note('parts not read', f'{name}: no Photos folder')
        report.count('parts not read')
        return [], {}
    files: dict[str, Path] = {}
    names: list[str] = []
    for folder in photo_dirs:
        for path in sorted(
            p for p in folder.iterdir() if p.is_file() and not DETAILS_FILE.match(p.name)
        ):
            names.append(path.name)
            files.setdefault(path.name, path)
    found = pairing.pair_part(rows, names)
    for row_name in found.rows_without_file:
        report.note('rows with no file', f'{name}: {row_name}')
    for file_name in found.files_without_row:
        report.note('files with no row', f'{name}: {file_name}')
    for file_name, why in found.ambiguous.items():
        report.note('names not paired', f'{name}/{file_name}: {why}')
    entries: dict[str, Entry] = {}
    stems: dict[str, set[str]] = {'image': set(), 'video': set()}
    for file_name in sorted(files):
        kind = _kind(file_name)
        if kind == 'other':
            report.count('other files ignored')
            continue
        stems[kind].add(PurePosixPath(file_name).stem)
        if kind == 'video':
            report.count('videos not imported')
            continue
        claims: dict[str, Any] | None = {}
        if file_name in found.paired:
            claims = _claims(found.paired[file_name], include_hidden, report)
        if claims is None:
            continue
        report.count('photo files')
        entries[file_name] = Entry(f'{name}/{PHOTOS_DIR}/{file_name}', files[file_name], claims)
    report.count(
        'probable Live Photo pairs (video half not imported)', len(stems['image'] & stems['video'])
    )
    titles = _albums(name, root, entries, report)
    return list(entries.values()), titles


# --- a Mac library exported by osxphotos ---------------------------------------------------------


def parse_xmp_time(text: str) -> tuple[str, str] | None:
    """``('taken_utc', 'YYYY-MM-DDTHH:MM:SSZ')`` for an ISO 8601 date-time with a zone, ``('taken_local',
    'YYYY-MM-DDTHH:MM:SS')`` for one without; ``None`` for any other form (never guessed)."""
    value = text.strip()
    if not _ISO_TIME.match(value):
        return None
    try:
        moment = dt.datetime.fromisoformat(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        return 'taken_local', moment.strftime('%Y-%m-%dT%H:%M:%S')
    return 'taken_utc', moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def _degrees(text: str, hemispheres: str, limit: int) -> float | None:
    found = _COORD.match(text.strip())
    if found is None or found['hemi'] not in hemispheres:
        return None
    minutes = float(found['min'])
    seconds = found['sec']
    if seconds is not None and '.' in found['min']:
        return None  # degrees, minutes and seconds: the minutes are whole
    if minutes >= 60 or (seconds is not None and float(seconds) >= 60):
        return None
    value = int(found['deg']) + minutes / 60 + (float(seconds) / 3600 if seconds else 0.0)
    if value > limit:
        return None
    return -value if found['hemi'] in 'SW' else value


def parse_xmp_position(latitude: str, longitude: str) -> tuple[float, float] | None:
    """The position of XMP's ``deg,min.mmK`` or ``deg,min,secK`` text, or ``None``."""
    lat, lon = _degrees(latitude, 'NS', 90), _degrees(longitude, 'EW', 180)
    return None if lat is None or lon is None else (lat, lon)


@dataclass
class Sidecar:
    """What one XMP sidecar says: claims, what was counted but not imported, what could not be read."""

    fields: dict[str, Any] = field(default_factory=dict)
    keywords: bool = False
    people: bool = False
    unreadable: bool = False
    problems: list[str] = field(default_factory=list)


def _property(root: Any, namespace: str, name: str) -> tuple[str | None, list[str]]:
    """A simple XMP property as an attribute or a child element: its text, and its ``rdf:li`` items."""
    scalar: str | None = None
    items: list[str] = []
    for description in root.iter(f'{RDF}Description'):
        attribute = description.get(f'{{{namespace}}}{name}')
        if attribute is not None:
            scalar = attribute.strip()
        child = description.find(f'{{{namespace}}}{name}')
        if child is None:
            continue
        listed = [(li.text or '').strip() for li in child.iter(f'{RDF}li')]
        if listed:
            items = [i for i in listed if i]
        else:
            scalar = (child.text or '').strip()
    return scalar, items


def read_sidecar(path: Path) -> Sidecar:
    """Read one XMP sidecar (``dc:description``, ``xmp:CreateDate``, ``xmp:Rating``, GPS; the keywords and
    the people are only noticed). Any DOCTYPE, bad XML or oversize file is a problem, not a crash."""
    found = Sidecar()
    try:
        if path.stat().st_size > MAX_XMP_BYTES:
            found.problems.append(f'over {MAX_XMP_BYTES:,} bytes')
            found.unreadable = True
            return found
        root = parse_xml_bytes(path.read_bytes())
    except (OSError, ValueError) as exc:
        found.problems.append(str(exc)[:200])
        found.unreadable = True
        return found
    scalar, items = _property(root, NS_DC, 'description')
    text = (items[0] if items else scalar) or ''
    if text:
        found.fields['description'] = text[:DESCRIPTION_MAX]
    rating, _ = _property(root, NS_XMP, 'Rating')
    if rating is not None:
        if not re.fullmatch(r'-?\d+', rating):
            found.problems.append(f'xmp:Rating {rating!r} is not a whole number')
        elif int(rating) == FAVOURITE_RATING:
            found.fields['favourite'] = (
                True  # any other rating says nothing: we keep favourites, not ratings
            )
    created, _ = _property(root, NS_XMP, 'CreateDate')
    if created:
        moment = parse_xmp_time(created)
        if moment is None:
            found.problems.append(f'xmp:CreateDate {created!r} is not an ISO 8601 date-time')
        else:
            found.fields[moment[0]] = moment[1]
    lat, _ = _property(root, NS_EXIF, 'GPSLatitude')
    lon, _ = _property(root, NS_EXIF, 'GPSLongitude')
    if lat or lon:
        place = parse_xmp_position(lat or '', lon or '')
        if place is None:
            found.problems.append(
                f'exif:GPSLatitude {lat!r} and GPSLongitude {lon!r} are not XMP degrees'
            )
        else:
            found.fields['place'] = place
    found.keywords = bool(_property(root, NS_DC, 'subject')[1])
    found.people = bool(_property(root, NS_IPTC_EXT, 'PersonInImage')[1])
    return found


def _sidecar_path(media: Path) -> Path | None:
    for candidate in (media.with_name(media.name + XMP_SUFFIX), media.with_suffix(XMP_SUFFIX)):
        if candidate.is_file():
            return candidate
    return None


def read_osxphotos(root: Path, report: common.Report) -> tuple[list[Entry], dict[str, str]]:
    """The files of an osxphotos export to upload with their sidecars' claims, and the albums its folders are."""
    entries: list[Entry] = []
    albums: dict[str, str] = {}
    for path in sorted(p for p in root.rglob('*') if p.is_file()):
        relative = path.relative_to(root)
        if path.suffix.lower() == XMP_SUFFIX:
            continue
        kind = _kind(path.name)
        if kind != 'image':
            report.count('videos not imported' if kind == 'video' else 'other files ignored')
            continue
        report.count('photo files')
        ref = f'osxphotos/{relative.as_posix()}'
        entry = Entry(ref, path)
        folder = relative.parent
        if folder != Path() and folder != Path(UNFILED_FOLDER):
            album = f'album:{folder.as_posix()}'
            albums[album] = folder.name
            entry.albums.add(album)
        sidecar_path = _sidecar_path(path)
        if sidecar_path is None:
            report.note('photos with no sidecar', ref)
        else:
            sidecar = read_sidecar(sidecar_path)
            entry.fields.update(sidecar.fields)
            for problem in sidecar.problems:
                report.note(
                    'sidecars not read' if sidecar.unreadable else 'values not read',
                    f'{ref}: {problem}',
                )
            if sidecar.keywords:
                report.count('photos with keywords (keywords are not imported)')
            if sidecar.people:
                report.count('photos naming people (names come in through face regions only)')
        entries.append(entry)
    return entries, albums


# --- what the claims add up to ------------------------------------------------------------------


def _merged(entries: list[Entry], ref: str, report: common.Report) -> dict[str, Any]:
    """One photo's wire fields from every entry that landed on it; a field whose entries disagree is left out
    and reported (never chosen)."""
    out: dict[str, Any] = {}
    for key in FIELD_KEYS:
        values = {json.dumps(e.fields[key]) for e in entries if key in e.fields}
        if len(values) > 1:
            report.note(
                'claims that disagree', f'{ref}: {key} left out ({len(values)} different values)'
            )
        elif values:
            out[key] = next(e.fields[key] for e in entries if key in e.fields)
    if 'taken_utc' in out:
        out.pop('taken_local', None)  # an instant beats a floating wall clock
    place = out.pop('place', None)
    if place is not None:
        out.update(latitude=place[0], longitude=place[1])
    return out


def build_items(
    photos: dict[str, list[Entry]], albums: dict[str, str], report: common.Report
) -> list[dict[str, Any]]:
    """Album items first, then one photo item per content, its albums the union of its entries'."""
    items: list[dict[str, Any]] = [
        {'subject_kind': 'album', 'source_ref': ref, 'title': title}
        for ref, title in sorted(albums.items())
    ]
    for image_id, entries in sorted(photos.items(), key=lambda kv: min(e.ref for e in kv[1])):
        ref = min(e.ref for e in entries)
        item: dict[str, Any] = {
            'source_ref': ref,
            'image_id': image_id,
            **_merged(entries, ref, report),
        }
        if 'description' in item:
            item['description'] = item['description'][:DESCRIPTION_MAX]
        refs = sorted({a for e in entries for a in e.albums})
        if refs:
            item['albums'] = refs
        items.append(item)
    return items


# --- the run ------------------------------------------------------------------------------------


def collect(
    api: common.ImportApi | None, entries: list[Entry], report: common.Report
) -> dict[str, list[Entry]]:
    """Upload the files (unless ``api`` is None: a dry run) and group the entries by the content id."""
    outcomes = (
        {}
        if api is None
        else common.ingest_files(api, [(e.ref, e.path) for e in entries], INGEST_SOURCE)
    )
    photos: dict[str, list[Entry]] = {}
    for entry in entries:
        image_id, why = outcomes.get(entry.ref, (entry.ref, None))
        if image_id is None:
            report.count('ingest failed')
            report.note('ingest failed', f'{entry.ref}: {why}')
            continue
        photos.setdefault(image_id, []).append(entry)
    report.count('photos (distinct content)', len(photos))
    return photos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=(
            'On your own Mac: osxphotos export <dir> --sidecar xmp --favorite-rating '
            f'--directory "{{folder_album}}". What is read from each source, and what is not: {NOTE}'
        ),
    )
    parser.add_argument('--project', required=True, help='the library project slug')
    parser.add_argument(
        '--icloud',
        type=Path,
        help='an iCloud Photos data copy: a folder of ZIP parts or of unpacked parts, or one part',
    )
    parser.add_argument(
        '--osxphotos',
        type=Path,
        help='a folder osxphotos export wrote on your Mac (XMP sidecars, one folder per album)',
    )
    parser.add_argument(
        '--unpack-to', type=Path, help='a new, empty folder for the ZIP parts of --icloud'
    )
    parser.add_argument(
        '--max-unpacked-gb',
        type=float,
        default=DEFAULT_MAX_UNPACKED_BYTES / 10**9,
        help='the most the ZIP parts may unpack to',
    )
    parser.add_argument(
        '--include-hidden',
        action='store_true',
        help='bring hidden photos in as archived (by default they are skipped and counted)',
    )
    parser.add_argument('--api-base', default='http://localhost:4603', help='the API address')
    api_auth.add_api_key_argument(parser)
    parser.add_argument('--report', type=Path, help='write the report as JSON here')
    parser.add_argument('--timeout', type=float, default=120.0, help='seconds for one API call')
    parser.add_argument(
        '--dry-run', action='store_true', help='pair and report; ingest and send nothing'
    )
    return parser


def _gather(
    args: argparse.Namespace, report: common.Report
) -> tuple[list[Entry], dict[str, str]] | int:
    """Every entry and album of the sources asked for, or the exit code of what stopped the run."""
    entries: list[Entry] = []
    albums: dict[str, str] = {}
    if args.icloud is not None:
        if not args.icloud.exists():
            return common.fail('--icloud must name a folder or ZIP that exists', EXIT_BAD_OPTION)
        parts, problems = find_parts(
            args.icloud, args.unpack_to, int(args.max_unpacked_gb * 10**9), report
        )
        if problems:
            code = EXIT_BAD_OPTION if problems[0] == NEEDS_UNPACK else EXIT_PRECONDITION
            return common.fail('\n'.join(problems), code)
        for name, root in sorted(parts.items()):
            found, titles = read_part(name, root, args.include_hidden, report)
            entries += found
            albums.update(titles)
    if args.osxphotos is not None:
        if not args.osxphotos.is_dir():
            return common.fail('--osxphotos must name a folder that exists', EXIT_BAD_OPTION)
        found, titles = read_osxphotos(args.osxphotos, report)
        entries += found
        albums.update(titles)
    return entries, albums


def run(
    argv: list[str] | None = None,
    *,
    api_factory: Callable[[str, str, float], common.ImportApi] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.icloud is None and args.osxphotos is None:
        return common.fail('give --icloud or --osxphotos (or both)', EXIT_BAD_OPTION)
    report = common.Report()
    gathered = _gather(args, report)
    if isinstance(gathered, int):
        return gathered
    entries, albums = gathered
    api: common.ImportApi | None = None
    if not args.dry_run:
        api = (api_factory or common.http_api_factory(args))(
            args.api_base, args.project, args.timeout
        )
    try:
        photos = collect(api, entries, report)
    except common.UploadError as exc:
        return common.fail(str(exc), EXIT_PRECONDITION)
    items = build_items(photos, albums, report)
    sent = True
    if api is not None:
        sent = common.send_batches(api, SOURCE, items, report)
    print(report.render())
    if args.report is not None:
        report.write(args.report)
    failed = (
        any(report.counts.get(k) for k in ('ingest failed', 'refused', 'parts not read'))
        or not sent
    )
    return EXIT_FAILED if failed else 0


if __name__ == '__main__':
    raise SystemExit(run())
