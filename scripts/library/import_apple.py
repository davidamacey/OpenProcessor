#!/usr/bin/env python3
"""Bring an iCloud Photos data copy into a library: the capture times, favourites and albums.

Runs outside the product (Apple's files change without notice), against the product's own routes and the shared
import parts of ``scripts/library/_import_common.py``: the photos go in through ``POST /ingest/upload``, then the
details go in batches to ``POST .../library/imports/apple_photos/batch``. Running it again changes nothing; a
field you changed in the product since is kept. It never logs in to an Apple service.

    python -m scripts.library.import_apple --project holiday --icloud /data/icloud-parts
    python -m scripts.library.import_apple --project holiday --icloud /data/icloud-zips \\
        --unpack-to /data/icloud-unpacked          # ZIP parts, unpacked one by one first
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

Exit codes: 0 done, 1 something failed (the report says what), 2 a bad option, 3 a missing precondition.
"""

from __future__ import annotations

import argparse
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

from scripts.bench._eval_api import HttpApi
from scripts.library import _apple_pairing as pairing, _import_common as common
from scripts.library._import_common import EXIT_BAD_OPTION, EXIT_FAILED, EXIT_PRECONDITION
from scripts.library.import_takeout import DEFAULT_MAX_UNPACKED_BYTES, _check_archives, _free_bytes
from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS, VIDEO_EXTENSIONS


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
        epilog=f'What is read from each source, and what is not: {NOTE}',
    )
    parser.add_argument('--project', required=True, help='the library project slug')
    parser.add_argument(
        '--icloud',
        type=Path,
        help='an iCloud Photos data copy: a folder of ZIP parts or of unpacked parts, or one part',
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
    return entries, albums


def run(
    argv: list[str] | None = None,
    *,
    api_factory: Callable[[str, str, float], common.ImportApi] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.icloud is None:
        return common.fail('give --icloud (an iCloud Photos data copy)', EXIT_BAD_OPTION)
    report = common.Report()
    gathered = _gather(args, report)
    if isinstance(gathered, int):
        return gathered
    entries, albums = gathered
    api: common.ImportApi | None = None
    if not args.dry_run:
        api = (api_factory or HttpApi)(args.api_base, args.project, args.timeout)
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
