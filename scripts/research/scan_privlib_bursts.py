#!/usr/bin/env python3
"""Scan a private photo library's metadata for bursts and Live Photo pairs (read only).

Only metadata is read, with ExifTool (https://exiftool.org/TagNames/Apple.html): Apple's
``BurstUUID`` (maker note 0x000b), ``ContentIdentifier`` (0x0011 in a HEIC or JPEG, and the
QuickTime tag of the paired MOV), capture time, make and model, ``ImageCaptureType``. No picture is
opened, viewed or described. ExifTool has no tag for the photo Apple picked in a burst (that choice
lives in the Photos database), so the groups carry no picked photo.

``scan`` runs one ExifTool per top-level folder, four at a time, and appends the tags to a private
TSV (not ``-fast2``: that option skips the maker notes, where Apple keeps both ids); folders already in the TSV's done-list are skipped, so a second call continues. It stops starting
folders after ``--max-seconds``. ``summarise`` reads the TSV and writes the private burst and pair
maps; both print numbers only.

    scan_privlib_bursts.py scan LIBRARY WORK_DIR [--max-seconds 3300] [--threads 4]
    scan_privlib_bursts.py summarise WORK_DIR
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path


EXTENSIONS = ('heic', 'jpg', 'jpeg', 'mov')
TAGS = (
    'BurstUUID',
    'ContentIdentifier',
    'DateTimeOriginal',
    'CreationDate',
    'Make',
    'Model',
    'ImageCaptureType',
)
FIELDS = ('Directory', 'FileName', *TAGS)
EXIFTOOL_TIMEOUT_S = 1800
RAW = 'raw_tags.private.tsv'
DONE = 'done_folders.private.txt'


def exiftool_command(folder: Path) -> list[str]:
    """ExifTool argv for one folder: tab-separated, numeric, only :data:`TAGS` and the path."""
    cmd = ['exiftool', '-T', '-n', '-fast', '-r', '-q', '-q', '-charset', 'filename=utf8']
    for ext in EXTENSIONS:
        cmd += ['-ext', ext]
    return [*cmd, '-Directory', '-FileName', *[f'-{t}' for t in TAGS], str(folder)]


def parse_line(line: str) -> dict[str, str] | None:
    """``{field: value}`` of one ExifTool ``-T`` line, empty values dropped; None for a bad line."""
    parts = line.rstrip('\n').split('\t')
    if len(parts) != len(FIELDS):
        return None
    row = {f: v for f, v in zip(FIELDS, parts, strict=True) if v not in {'', '-'}}
    if 'Directory' not in row or 'FileName' not in row:
        return None
    row['path'] = f'{row.pop("Directory")}/{row.pop("FileName")}'
    return row


def scan_folder(folder: Path) -> tuple[Path, str, int]:
    """Run ExifTool over one folder: ``(folder, tab-separated lines, bad-line count)``."""
    done = subprocess.run(  # nosec B603  fixed argv, folder is a directory under the library
        exiftool_command(folder),
        capture_output=True,
        text=True,
        errors='replace',
        timeout=EXIFTOOL_TIMEOUT_S,
        check=False,
    )
    good = [ln for ln in done.stdout.splitlines() if parse_line(ln) is not None]
    return (
        folder,
        '\n'.join(good) + ('\n' if good else ''),
        len(done.stdout.splitlines()) - len(good),
    )


def do_scan(args: argparse.Namespace) -> int:
    args.work.mkdir(parents=True, exist_ok=True)
    done_path = args.work / DONE
    done = set(done_path.read_text().splitlines()) if done_path.is_file() else set()
    todo = [p for p in sorted(args.library.iterdir()) if p.is_dir() and p.name not in done]
    deadline = time.monotonic() + args.max_seconds
    bad = 0
    scanned = 0
    with (
        ThreadPoolExecutor(args.threads) as pool,
        (args.work / RAW).open('a', encoding='utf-8') as raw,
        done_path.open('a', encoding='utf-8') as done_out,
    ):
        pending: set[Future[tuple[Path, str, int]]] = set()
        queue = iter(todo)
        while True:
            while len(pending) < args.threads and time.monotonic() < deadline:
                folder = next(queue, None)
                if folder is None:
                    break
                pending.add(pool.submit(scan_folder, folder))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                folder, text, n_bad = fut.result()
                raw.write(text)
                done_out.write(f'{folder.name}\n')
                raw.flush()
                done_out.flush()
                bad += n_bad
                scanned += 1
    for path in (args.work / RAW, done_path):
        path.chmod(0o600)
    left = len(todo) - scanned
    print(json.dumps({'folders_scanned': scanned, 'folders_left': left, 'bad_lines': bad}))
    return 0


def group_bursts(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    """Image rows by Apple burst id (ids held by two or more photos only), in time order."""
    by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if 'BurstUUID' in row:
            by_id[row['BurstUUID']].append(row)
    return {
        k: sorted(v, key=lambda r: (r.get('DateTimeOriginal', ''), r['path']))
        for k, v in by_id.items()
        if len(v) >= 2
    }


def pair_live_photos(rows: list[dict[str, str]]) -> tuple[list[tuple[str, str]], Counter[str]]:
    """``(image path, movie path)`` pairs by shared ``ContentIdentifier`` and the counts of what is
    left unpaired. A movie row is one whose path ends in ``.mov``."""
    images: dict[str, list[str]] = defaultdict(list)
    movies: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        cid = row.get('ContentIdentifier')
        if cid is None:
            continue
        (movies if row['path'].lower().endswith('.mov') else images)[cid].append(row['path'])
    pairs = [
        (i, m)
        for cid, imgs in images.items()
        for i, m in itertools.product(imgs, movies.get(cid, []))
    ]
    counts = Counter(
        paired=len(pairs),
        image_ids_without_movie=sum(1 for c in images if c not in movies),
        movie_ids_without_image=sum(1 for c in movies if c not in images),
    )
    return pairs, counts


def summary(
    rows: list[dict[str, str]], bursts: dict[str, list[dict[str, str]]], counts: Counter[str]
) -> dict[str, object]:
    """Numbers only."""
    sizes = Counter(len(v) for v in bursts.values())
    return {
        'rows': len(rows),
        'rows_with_capture_time': sum(
            1 for r in rows if 'DateTimeOriginal' in r or 'CreationDate' in r
        ),
        'rows_with_burst_id': sum(1 for r in rows if 'BurstUUID' in r),
        'burst_groups_of_2_or_more': len(bursts),
        'photos_in_those_groups': sum(len(v) for v in bursts.values()),
        'burst_groups_of_3_or_more': sum(n for s, n in sizes.items() if s >= 3),
        'burst_size_counts': {str(k): v for k, v in sorted(sizes.items())},
        'live_photo_pairs': counts['paired'],
        'image_ids_without_movie': counts['image_ids_without_movie'],
        'movie_ids_without_image': counts['movie_ids_without_image'],
        'picked_photo_tag_in_files': False,
    }


def do_summarise(args: argparse.Namespace) -> int:
    rows = [
        r
        for ln in (args.work / RAW).read_text(encoding='utf-8').splitlines()
        if (r := parse_line(ln))
    ]
    bursts = group_bursts(rows)
    pairs, counts = pair_live_photos(rows)
    out = args.work / 'privlib_bursts.private.json'
    out.write_text(
        json.dumps(
            {
                'groups': [
                    {'burst_id': k, 'files': [r['path'] for r in v]} for k, v in bursts.items()
                ]
            }
        )
    )
    pairs_out = args.work / 'privlib_live_pairs.private.json'
    pairs_out.write_text(json.dumps(pairs))
    out.chmod(0o600)
    pairs_out.chmod(0o600)
    print(json.dumps(summary(rows, bursts, counts), sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    scan = sub.add_parser('scan')
    scan.add_argument('library', type=Path)
    scan.add_argument('work', type=Path)
    scan.add_argument('--max-seconds', type=float, default=3300.0)
    scan.add_argument('--threads', type=int, default=4)
    summ = sub.add_parser('summarise')
    summ.add_argument('work', type=Path)
    args = parser.parse_args(argv)
    return do_scan(args) if args.cmd == 'scan' else do_summarise(args)


if __name__ == '__main__':
    sys.exit(main())
