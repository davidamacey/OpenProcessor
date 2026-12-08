#!/usr/bin/env python3
"""Evaluation kit of chapter 12 (prints and photo books): the public-data rows of the gate, through the routes.

Every bar, the PDF rule list (``_print_rules.py``) and the vision rubric (``_print_eval_vision.py``) are written
here and there before anything is scored: ``BARS`` is read by a test without running a row. A row makes its documents
through ``POST {L}/prints``, exports them, downloads the files and checks them; every document it makes is recorded
in ``<work>/cases/<project>.json`` so ``faces``, ``resolution`` and ``vision`` read the outputs of the rows that made
them. The kit runs once per image encoder: one project on PE, one on MobileCLIP (``--project``).

    # 1. the public library (the memories kit's prepare: commons_faces series + COCO fill + utility photos), the
    #    plan (five birth dates, one on 29 February; the album of 300 in a fixed order; the year)
    python -I scripts/bench/library_eval_prints.py --prepare --work <dir> --commons <commons_faces dir> \
        --utility <utility_photos dir> --fill <coco val2017 images> --fill-annotations <instances_val2017.json> \
        --hires <commons_hires dir>

    # 2. once per library: ingest, group people, build memories, make the album; then a row (or ``--row all``)
    python -I scripts/bench/library_eval_prints.py --project <slug> --work <dir> --library
    python -I scripts/bench/library_eval_prints.py --project <slug> --work <dir> --row book \
        [--derived-root <the derived store folder>]

    # 3. the vision check: render every page, then the judge fills judgements.json, then score
    python -I scripts/bench/library_eval_prints.py --project <slug> --work <dir> --row vision --prepare
    python -I scripts/bench/library_eval_prints.py --project <slug> --work <dir> --row vision --score
    # the crop check alone (each placed picture of the shipped PDFs against the cut the layout asked for, SSIM 0.95):
    python -I scripts/bench/library_eval_prints.py --project <slug> --work <dir> --row crops

The product's own routes are called by the names of ``chapters/12_lanes/INTERFACE.md`` section 11 and read with the
models of section 12 (``PrintDocument`` pages, slots and texts); a field a route does not serve stops the row with
the missing name. Only counts and rates are printed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    _print_eval_plant as plant,
    _print_eval_rows_book as rows_book,
    _print_eval_rows_calendar as rows_calendar,
    _print_eval_rows_eligibility as rows_eligibility,
    _print_eval_rows_files as rows_files,
    _print_eval_rows_layout as rows_layout,
    _print_eval_vision as vision,
    library_eval_memories as mem,
)
from scripts.bench._eval_api import (
    exit_code,
    group_people,
    ingest,
    paged,
    refuse,
    report_ingest_failures,
    wait_job,
)
from scripts.bench._print_eval_kit import JOB_TIMEOUT, KIT_ALBUM, Kit, PrintApi, Prints
from scripts.lib import api_auth


SOURCE = 'prints-kit'
ALBUM_SIZE = 300
ALBUM_ADD_TIMEOUT = 600.0
# five birth dates (month, day, year) for the calendar row; one is 29 February
BIRTH_DATES = ((2, 29, 1996), (3, 14, 1988), (7, 4, 1990), (11, 30, 1975), (12, 25, 2001))


# ------------------------------------------------------------------ the public library and the plan


def capture_dates(photos: list[dict[str, Any]]) -> list[date]:
    """The capture day of each manifest photo, as ``prepare`` wrote it (``mem.taken`` of its series and slot)."""
    slots: dict[int, int] = {}
    days = []
    for photo in photos:
        series = photo['series']
        stamp = mem.taken(series, slots.get(series, 0))
        slots[series] = slots.get(series, 0) + 1
        days.append(date(int(stamp[:4]), int(stamp[5:7]), int(stamp[8:10])))
    return days


def plan_of(manifest: dict[str, Any], seed: int) -> dict[str, Any]:
    """The fixed plan of the kit: the album of 300 (the high-resolution photos, then a seeded pick of the rest) and the busiest year."""
    photos = manifest['photos']
    files = [p['file'] for p in photos]
    hires = [p['file'] for p in photos if p.get('kind') == plant.HIRES_KIND]
    others = [f for f in files if f not in hires]
    if len(files) < ALBUM_SIZE:
        refuse(f'the library holds {len(files)} photos, the album of the kit needs {ALBUM_SIZE}')
    years: dict[int, int] = {}
    for day in capture_dates(photos):
        years[day.year] = years.get(day.year, 0) + 1
    return {
        'seed': seed,
        'album_files': hires + random.Random(seed).sample(others, ALBUM_SIZE - len(hires)),
        'year': max(years, key=lambda y: (years[y], -y)),
        'birth_dates': [list(d) for d in BIRTH_DATES],
    }


def plant_into(library: Path, manifest_path: Path, hires: Path) -> None:
    """Add the high-resolution photos and the planted person to the library once (see ``_print_eval_plant``)."""
    manifest = json.loads(manifest_path.read_text())
    if plant.plant(manifest, library, hires):
        manifest_path.write_text(json.dumps(manifest))


def prepare(args: argparse.Namespace) -> int:
    """Write the library photos (the memories kit's prepare) and ``plan.json``; a second run changes nothing."""
    library = args.work / 'library'
    manifest_path = library / 'manifest.json'
    if not manifest_path.is_file():
        code = mem.main(
            [
                '--prepare', '--work', str(library), '--commons', str(args.commons),
                '--utility', str(args.utility), '--fill', str(args.fill),
                '--fill-annotations', str(args.fill_annotations),
                '--references', str(args.references),
                '--series', str(args.series), '--seed', str(args.seed),
            ]
        )  # fmt: skip
        if code:
            return code
    plant_into(library, manifest_path, args.hires)
    plan_path = args.work / 'plan.json'
    if not plan_path.is_file():
        plan_path.write_text(json.dumps(plan_of(json.loads(manifest_path.read_text()), args.seed)))
    print(f'prepared: {library} and {plan_path}')
    return 0


# ------------------------------------------------------------------ command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument(
        '--library',
        action='store_true',
        help='ingest the prepared photos, group, build memories, make the album',
    )
    ap.add_argument(
        '--score', action='store_true', help='--row vision: score the filled judgements.json'
    )
    ap.add_argument('--row', choices=[*ROW_FUNCTIONS, 'all'])
    ap.add_argument(
        '--timing', action='store_true', help='print the measurements of chapter section 6'
    )
    ap.add_argument('--work', type=Path)
    ap.add_argument('--project')
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--commons', type=Path, help='the commons_faces folder')
    ap.add_argument(
        '--references',
        type=Path,
        help='--prepare: the curated identity_references.json (identity_references_review.py)',
    )
    ap.add_argument('--utility', type=Path, help='the utility_photos folder')
    ap.add_argument(
        '--hires',
        type=Path,
        help='--prepare: the commons_hires folder (the size ladder of the prints row)',
    )
    ap.add_argument('--fill', type=Path, help='the COCO val2017 image folder')
    ap.add_argument('--fill-annotations', type=Path, help='the COCO instances_val2017.json')
    ap.add_argument('--series', type=int, default=mem.DEFAULT_SERIES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ingest-root', help='the path of <work>/library as the API container sees it')
    ap.add_argument('--derived-root', type=Path, help='the derived store folder (the Disk bar)')
    return ap


def print_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row['verdict'] == 'not_measured':
            print(f'{row["bar"]}: not measured ({row["reason"]})')
        else:
            print(
                f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, upper95 {row["upper95"]:.4f})'
            )


# makers first (they record the documents), then the rows that read them, then the one that changes the library
ROW_FUNCTIONS = {
    'book': rows_book.row_book,
    'book_sources': rows_book.row_book_sources,
    'profiles': rows_layout.row_profiles,
    'calendar': rows_calendar.row_calendar,
    'prints': rows_files.row_prints,
    'sheets': rows_files.row_sheets,
    'faces': rows_layout.row_faces,
    'resolution': rows_layout.row_resolution,
    'eligibility': rows_eligibility.row_eligibility,
    'crops': vision.row_crops,
    'vision': vision.row_vision,
}


def ensure_album(api: Prints, plan: dict[str, Any], manifest: dict[str, Any]) -> None:
    """The album of the plan, its 300 photos added in the plan's order; nothing happens when it already exists."""
    if any(a['title'] == KIT_ALBUM for a in paged(api, '/library/albums', 'albums')):
        return
    ids = {p['file']: p['image_id'] for p in manifest['photos']}
    album = api.post('/library/albums', {'title': KIT_ALBUM, 'sort': 'position'})
    added = api.post(
        f'/library/albums/{album["album_id"]}/photos',
        {'selection': {'image_ids': [ids[f] for f in plan['album_files']]}},
    )
    if added.get('job_id'):
        wait_job(api, added['job_id'], ALBUM_ADD_TIMEOUT)


def print_timing(kit: Kit) -> None:
    """The measurements of the chapter's section 6 that the kit can take; what it cannot is named, not guessed."""
    for case in kit.cases.all():
        e = case.extra
        per_page = e['bytes'] / e['pages'] if e.get('pages') else 0
        print(
            f'timing {case.row}/{case.label}: {e["pages"]} pages, layout {e["layout_s"]:.1f} s, '
            f'export {e["export_s"]:.1f} s, {e["bytes"]} bytes ({per_page:.0f} bytes per page)'
        )
    mechanical = kit.work / 'vision' / kit.project / 'mechanical.json'
    if mechanical.is_file() and 'pages_per_minute' in json.loads(mechanical.read_text()):
        rate = json.loads(mechanical.read_text())['pages_per_minute']
        print(f'timing vision render: {rate:.0f} pages per minute')
    print(
        'timing peak memory of the program: not measured (it runs in the library worker; read docker stats there)'
    )
    print(
        'timing derived bytes written and forgotten per export: not measured (the kit lists the store before and after only)'
    )


def library(api: Prints, args: argparse.Namespace) -> None:
    """Ingest the prepared photos (a stored photo is skipped), group the people, build the memories, make the album."""
    path = args.work / 'library' / 'manifest.json'
    manifest = json.loads(path.read_text())
    root = args.ingest_root or str(args.work / 'library')
    failed = ingest(api, manifest['photos'], root, SOURCE)
    if report_ingest_failures(failed, len(manifest['photos'])):
        refuse('some photos did not ingest: the rows would not measure the planned library')
    path.write_text(json.dumps(manifest))
    group_people(api, JOB_TIMEOUT)
    mem.build(api, JOB_TIMEOUT)
    ensure_album(api, json.loads((args.work / 'plan.json').read_text()), manifest)


def main(argv: list[str] | None = None, api: Prints | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.prepare and not args.row:
        if not (
            args.work
            and args.commons
            and args.utility
            and args.fill
            and args.fill_annotations
            and args.references
            and args.hires
        ):
            ap.error(
                '--prepare needs --commons, --utility, --fill, --fill-annotations, --work, --references and --hires'
            )
        return prepare(args)
    if not (args.project and args.work and (args.row or args.library)):
        ap.error('a run needs --project, --work and --row or --library')
    api = api or PrintApi(
        args.api, args.project, timeout=120.0, headers=api_auth.headers_for(args.api, args)
    )
    if args.library:
        library(api, args)
        if not args.row:
            return 0
    started = time.monotonic()
    kit = Kit(api, args)
    selected = (
        tuple(r for r in ROW_FUNCTIONS if r != 'vision') if args.row == 'all' else (args.row,)
    )
    rows: list[dict[str, Any]] = []
    for name in selected:
        rows += ROW_FUNCTIONS[name](kit)
    print_rows(rows)
    if args.timing:
        print_timing(kit)
    print(f'elapsed {time.monotonic() - started:.0f} s')
    return exit_code(rows)


if __name__ == '__main__':
    sys.exit(main())
