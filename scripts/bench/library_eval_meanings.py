#!/usr/bin/env python3
"""Meanings evaluation of the photo library (phase P2c, lane L-C5): wrong matches of ten named meanings.

Four steps (spec: ``30_p2c_create.md`` section 11 and the gate row "Meanings: wrong matches"):

    # 1. ingest the public test library: COCO val2017 and the utility photos (paths as the API sees them)
    python -I scripts/bench/library_eval_meanings.py --ingest --project <slug> --work <dir> \
        --coco <coco_val2017 dir> --utility <utility_photos dir> [--coco-api-root P] [--utility-api-root P]

    # (the operator builds the meanings: POST {L}/meanings/build, wait for the job)

    # 2. write 10 made-up groups of 5 to 30 matched photos as copies with capture times, ingest, build events
    python -I scripts/bench/library_eval_meanings.py --groups --project <slug> --work <dir> \
        [--groups-api-root <path of --work/groups seen by the API>]

    # 3. pick the matches to judge and write the contact sheets; without --verdicts it stops there
    python -I scripts/bench/library_eval_meanings.py --project <slug> --work <dir> --coco <dir> --utility <dir>

    # 4. count the verdict file the coordinator's judge wrote
    python -I scripts/bench/library_eval_meanings.py --project <slug> --work <dir> --coco <dir> --utility <dir> \
        --verdicts <file>

Nobody labels the photos. Step 3 writes ``sheets/*.jpg`` (at most ``SHEET_CELLS`` numbered cells each) and
``picks.json`` (pick id to meaning, sheet, cell and image id; for a group the meanings the event stored).
One Haiku agent judges every pick and writes one JSON line per pick, ``{"id": "snow:07", "verdict":
"right" | "wrong"}``; step 4 counts that file. Without it the script prints "judging pending" and exits 2.

Registered before any score (bars are never moved; one-sided 95 % Clopper-Pearson bounds from
``_eval_stats`` are printed with every rate):

* for each of ``MEANINGS``: ``SAMPLE`` matches the product stored, picked at random with the fixed seed
  ``SEED``; at most 0.10 of them wrong (5 of 50; a meaning with fewer than 50 matches is judged on all of
  them, at most 1 wrong in 10, so the rule is the same rate). Read through ``GET {L}/meanings/{id}/photos``.
* group mode: up to ``GROUPS`` groups (one per meaning, ``GROUP_MIN`` to ``GROUP_MAX`` photos), built as
  events by capture time and read through the ``meanings`` field of ``GET {L}/events/{id}``; at most 0.20
  (2 of 10) judged wrong. The meanings of the groups are NOT ``MEANINGS``: the product judges an event only
  against meanings of mode ``group`` (the ``event_kind`` ones such as dinner, winter_sport, cycling), so
  ``group_meaning_names`` reads those names from ``examples/meanings/default.json`` and ``make_groups`` keeps
  the ones with at least ``GROUP_MIN`` stored matches in the library. Fewer than ``GROUP_MEANINGS_MIN``
  qualifying stops the run with exit 8 (precondition); between that and ``GROUPS`` the bar counts over the
  groups built. A group with no event, or whose event stored no meaning at all, counts wrong without a
  verdict (a run where every event is empty says so on stderr and fails). Group days start at
  ``FIRST_GROUP_DAY`` (July 2019), apart from the May 2019 days of earlier photo-mode groups.

Not measured, never a failure of that row: every row while ``GET {L}/meanings/status`` says ``off`` (the run
then exits 4), a meaning that is not listed or has no stored match. Only ``MEASURED_BY_R8`` meanings have
thresholds measured on public data (run R8); the other rows say they used the phrase floor (the route
does not serve which threshold applied). Also printed, with no bar: how many of the utility photos the
product put in a ``utility`` meaning (k of n). Exit 1 on a miss, 2 while judging is pending, 3 when a
sample is below its minimum, 8 when too few group meanings have stored matches. Only counts and rates are printed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import (
    EXIT_BARS_MISSED,
    EXIT_TOO_FEW,
    Api,
    Bar,
    HttpApi,
    Reader,
    ingest,
    judge,
    paged,
    refuse,
    report_ingest_failures,
    run_job,
    write_exif_time,
)
from scripts.bench.library_eval_memories import JOB_TIMEOUT_SECONDS, utility_paths
from scripts.lib import api_auth


MEANINGS = (
    'snow',
    'sunset',
    'forest',
    'mountains',
    'food',
    'water',
    'city',
    'indoor',
    'pets',
    'screenshot',
)
MEASURED_BY_R8 = frozenset({'snow', 'sunset', 'forest', 'mountains'})
SAMPLE = 50
SEED = 0
WRONG = Bar('wrong_matches', 0.10, 1.0, 'upper', 1)
GROUPS = 10
GROUP_MIN = 5
GROUP_MAX = 30
GROUP_MEANINGS_MIN = (
    5  # fewer group-mode meanings with stored matches is too thin a sample to score
)
GROUP_WRONG = Bar('wrong_groups', 0.20, 1.0, 'upper', GROUP_MEANINGS_MIN)
TEMPLATE = _REPO_ROOT / 'examples' / 'meanings' / 'default.json'
SHEET_CELLS = 25
CELL_PX = 224
CAPTION_PX = 22
SHEET_COLUMNS = 5
KINDS = ['theme', 'setting', 'utility', 'event_kind']
FIRST_GROUP_DAY = datetime(
    2019, 7, 1, 9, 0, 0, tzinfo=UTC
)  # zone-less EXIF time; clear of the May groups
GROUP_SPACING_DAYS = 2
GROUP_GAP_MINUTES = 3
SOURCE = 'library_eval_meanings'
EXIT_PENDING = 2
EXIT_NOT_MEASURED = 4


# ------------------------------------------------------------------ the test library


def list_sources(coco: Path, utility: Path) -> list[dict[str, Any]]:
    """Every COCO val2017 photo and every distinct utility photo, by path under its folder."""
    photos = [
        {'file': f'val2017/{p.name}', 'set': 'coco'}
        for p in sorted((coco / 'val2017').glob('*.jpg'))
    ]
    return photos + [{'file': p, 'set': 'utility'} for p in utility_paths(utility)]


def ingest_sources(
    api: Api, photos: list[dict[str, Any]], roots: dict[str, str]
) -> list[dict[str, str]]:
    failed: list[dict[str, str]] = []
    for name, root in roots.items():
        failed += ingest(api, [p for p in photos if p['set'] == name], root, SOURCE)
    return failed


def local_path(p: dict[str, Any], roots: dict[str, Path]) -> Path:
    return roots[p['set']] / str(p['file'])


def matches_of(api: Reader, meaning_id: str) -> list[str]:
    return [t['image_id'] for t in paged(api, f'/library/meanings/{meaning_id}/photos', 'photos')]


def group_meaning_names(template: Path = TEMPLATE) -> list[str]:
    """Names of the shipped meanings of mode ``group``, the only ones the product judges an event against."""
    shipped = json.loads(template.read_text())['meanings']
    return [m['name'] for m in shipped if m.get('mode') == 'group']


def listed_meanings(api: Reader, names: tuple[str, ...] | list[str] = MEANINGS) -> dict[str, str]:
    """Name to ``meaning_id`` of the listed meanings of every kind, among ``names``."""
    items = paged(api, '/library/meanings', 'items', kind=KINDS)
    return {i['name']: i['meaning_id'] for i in items if i['name'] in names}


def group_time(k: int, slot: int) -> datetime:
    return FIRST_GROUP_DAY + timedelta(
        days=k * GROUP_SPACING_DAYS, minutes=slot * GROUP_GAP_MINUTES
    )


def make_groups(
    api: Api,
    library: list[dict[str, Any]],
    roots: dict[str, Path],
    work: Path,
    writer: Any = write_exif_time,
) -> list[dict[str, Any]]:
    """One group per group-mode meaning (up to ``GROUPS``): copies of 5 to 30 of its stored matches.

    Each copy has a capture time. Exits 8 when fewer than ``GROUP_MEANINGS_MIN`` meanings qualify.
    """
    import shutil

    by_id = {p['image_id']: p for p in library}
    names = group_meaning_names()
    ids = listed_meanings(api, names)
    qualifying: list[tuple[str, list[str]]] = []
    for name in names:
        found = [i for i in matches_of(api, ids[name]) if i in by_id] if name in ids else []
        if len(found) >= GROUP_MIN:
            qualifying.append((name, found))
    if len(qualifying) < GROUP_MEANINGS_MIN:
        refuse(
            f'only {len(qualifying)} of {len(names)} group-mode meanings have {GROUP_MIN} or more '
            f'stored matches in the library; {GROUP_MEANINGS_MIN} are needed (build the meanings first)'
        )
    (work / 'groups').mkdir(parents=True, exist_ok=True)
    groups: list[dict[str, Any]] = []
    for k, (name, found) in enumerate(qualifying[:GROUPS]):
        rng = random.Random(SEED + k)
        size = rng.randint(GROUP_MIN, min(GROUP_MAX, len(found)))
        files = []
        for slot, image_id in enumerate(rng.sample(sorted(found), size)):
            src = local_path(by_id[image_id], roots)
            dest = work / 'groups' / f'h{k:02d}_{slot:03d}{src.suffix}'
            shutil.copyfile(src, dest)
            writer(dest, group_time(k, slot).strftime('%Y:%m:%d %H:%M:%S'))
            files.append({'file': f'h{k:02d}_{slot:03d}{src.suffix}'})
        groups.append(
            {'meaning': name, 'day': group_time(k, 0).strftime('%Y-%m-%d'), 'photos': files}
        )
    return groups


# ------------------------------------------------------------------ picks and sheets


def pick_sample(ids: list[str], meaning_index: int) -> list[str]:
    """``SAMPLE`` of the matches at random with the fixed seed; all of them when fewer."""
    ordered = sorted(ids)
    if len(ordered) <= SAMPLE:
        return ordered
    return sorted(random.Random(SEED + meaning_index).sample(ordered, SAMPLE))


def draw_sheet(files: list[Path], out: Path, caption: str | None = None) -> None:
    """A numbered contact sheet of at most ``SHEET_CELLS`` photos, under an optional caption line."""
    from PIL import Image, ImageDraw

    rows = -(-len(files) // SHEET_COLUMNS)
    top = CAPTION_PX if caption else 0
    sheet = Image.new('RGB', (SHEET_COLUMNS * CELL_PX, rows * CELL_PX + top), 'white')
    draw = ImageDraw.Draw(sheet)
    if caption:
        draw.text((6, 4), caption, fill='black')
    for n, path in enumerate(files):
        x, y = (n % SHEET_COLUMNS) * CELL_PX, (n // SHEET_COLUMNS) * CELL_PX + top
        with Image.open(path) as opened:
            cell = opened.convert('RGB')
        cell.thumbnail((CELL_PX - 4, CELL_PX - 4))
        sheet.paste(cell, (x + 2, y + 2))
        draw.rectangle((x + 2, y + 2, x + 30, y + 18), fill='black')
        draw.text((x + 6, y + 4), str(n), fill='white')
    sheet.save(out, quality=85)


def write_sheets(
    picks: list[dict[str, Any]], files: dict[str, Path], sheets: Path
) -> list[dict[str, Any]]:
    """Chunk the picks of every meaning into sheets; the picks come back with ``sheet`` and ``cell``."""
    sheets.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for kind in dict.fromkeys(p['kind'] for p in picks):
        mine = [p for p in picks if p['kind'] == kind]
        for s, start in enumerate(range(0, len(mine), SHEET_CELLS)):
            chunk = mine[start : start + SHEET_CELLS]
            name = f'{kind}_{s:02d}.jpg'
            draw_sheet([files[p['image_id']] for p in chunk], sheets / name)
            out += [{**p, 'sheet': name, 'cell': c} for c, p in enumerate(chunk)]
    return out


# ------------------------------------------------------------------ scoring


def count_verdicts(path: Path) -> dict[str, str]:
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    verdicts = {r['id']: r['verdict'] for r in rows}
    bad = sorted(v for v in verdicts.values() if v not in ('right', 'wrong'))
    if bad:
        raise SystemExit(f'{len(bad)} verdicts are neither "right" nor "wrong"')
    return verdicts


def meaning_row(name: str, picks: list[dict[str, Any]], verdicts: dict[str, str]) -> dict[str, Any]:
    mine = [p for p in picks if p['meaning'] == name]
    row = judge(WRONG, sum(verdicts[p['id']] == 'wrong' for p in mine), len(mine), 0)
    row['bar'] = f'wrong_matches:{name}'
    if name not in MEASURED_BY_R8:
        row['threshold'] = 'phrase floor (run R8 measured only four meanings)'
    return row


def group_row(
    picks: list[dict[str, Any]],
    verdicts: dict[str, str],
    without_event: int,
    without_meaning: int = 0,
) -> dict[str, Any]:
    """Judged groups plus the unjudged wrong ones: no event, or an event that stored no meaning."""
    mine = [p for p in picks if p['kind'] == 'group']
    unjudged = without_event + without_meaning
    wrong = sum(verdicts[p['id']] == 'wrong' for p in mine) + unjudged
    row = judge(GROUP_WRONG, wrong, len(mine) + unjudged, 0)
    row['groups_without_event'] = without_event
    row['groups_without_meaning'] = without_meaning
    return row


def utility_recall(api: Api, library: list[dict[str, Any]]) -> dict[str, int]:
    """How many of the utility photos the product put in a ``utility`` meaning."""
    util = [p for p in library if p['set'] == 'utility']
    k = sum(
        any(
            m['kind'] == 'utility'
            for m in api.get(f'/library/photos/{p["image_id"]}/meanings')['meanings']
        )
        for p in util
    )
    return {'k': k, 'n': len(util)}


def group_events(api: Api, groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The stored meaning names of the event that holds each group (``None`` when no event was built)."""
    by_day: dict[str, dict[str, Any]] = {}
    for card in paged(api, '/library/events', 'events'):
        day = card['start_local'][:10]
        if day not in by_day or card['photo_count'] > by_day[day]['photo_count']:
            by_day[day] = card
    out = []
    for g in groups:
        found = by_day.get(g['day'])
        names = None
        if found:
            detail = api.get(f'/library/events/{found["event_id"]}')
            names = [m['name'] for m in detail['meanings']]
        out.append({**g, 'event_meanings': names})
    return out


def collect_picks(
    api: Api, ids: dict[str, str], library: list[dict[str, Any]], groups: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    by_id = {p['image_id'] for p in library}
    picks: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for k, name in enumerate(MEANINGS):
        if name not in ids:
            skipped[name] = 'not listed'
            continue
        found = [i for i in matches_of(api, ids[name]) if i in by_id]
        if not found:
            skipped[name] = 'no stored match'
            continue
        picks += [
            {'id': f'{name}:{n:02d}', 'meaning': name, 'kind': name, 'image_id': i}
            for n, i in enumerate(pick_sample(found, k))
        ]
    for n, g in enumerate(groups):
        if not g['event_meanings']:
            continue
        picks.append(
            {
                'id': f'group:{n:02d}',
                'meaning': g['meaning'],
                'kind': 'group',
                'group': n,
                'event_meanings': g['event_meanings'],
            }
        )
    return picks, skipped


def sheet_picks(
    picks: list[dict[str, Any]],
    files: dict[str, Path],
    group_files: dict[int, list[Path]],
    sheets: Path,
) -> list[dict[str, Any]]:
    """Write every sheet; the picks come back with ``sheet`` (and ``cell`` for a single photo)."""
    singles = [p for p in picks if p['kind'] != 'group']
    out = write_sheets(singles, files, sheets) if singles else []
    for p in (p for p in picks if p['kind'] == 'group'):
        name = f'group_{p["group"]:02d}.jpg'
        caption = f'group meaning: {p["meaning"]} | event stored: {", ".join(p["event_meanings"])}'
        draw_sheet(group_files[p['group']][:SHEET_CELLS], sheets / name, caption)
        out.append({**p, 'sheet': name})
    return out


def run_score(
    api: Api,
    work: Path,
    roots: dict[str, Path],
    verdicts_file: Path | None,
) -> tuple[list[dict[str, Any]], int]:
    status = api.get('/library/meanings/status')
    if status['state'] != 'on':
        return [
            {'bar': 'meanings', 'verdict': 'not_measured', 'reason': 'meanings off'}
        ], EXIT_NOT_MEASURED
    library = json.loads((work / 'library.json').read_text())['photos']
    groups = group_events(api, json.loads((work / 'groups.json').read_text()))
    ids = listed_meanings(api)
    picks, skipped = collect_picks(api, ids, library, groups)
    if verdicts_file is None:
        files = {p['image_id']: local_path(p, roots) for p in library}
        group_files = {
            n: [work / 'groups' / ph['file'] for ph in g['photos']] for n, g in enumerate(groups)
        }
        picked = sheet_picks(picks, files, group_files, work / 'sheets')
        (work / 'picks.json').write_text(json.dumps(picked))
        print(f'judging pending: {len(picked)} picks on {len({p["sheet"] for p in picked})} sheets')
        return [], EXIT_PENDING
    verdicts = count_verdicts(verdicts_file)
    missing = [p['id'] for p in picks if p['id'] not in verdicts]
    if missing:
        print(f'judging pending: {len(missing)} picks have no verdict')
        return [], EXIT_PENDING
    rows = [
        meaning_row(n, picks, verdicts)
        if n not in skipped
        else {'bar': f'wrong_matches:{n}', 'verdict': 'not_measured', 'reason': skipped[n]}
        for n in MEANINGS
    ]
    without = sum(g['event_meanings'] is None for g in groups)
    empty = sum(g['event_meanings'] == [] for g in groups)
    if groups and empty + without == len(groups):
        print(
            f'every group event stored no meaning ({empty} empty, {without} without event): '
            'group mode judged nothing',
            file=sys.stderr,
        )
    rows.append(group_row([p for p in picks if p['kind'] == 'group'], verdicts, without, empty))
    rows.append(
        {
            'bar': 'utility_photos_in_a_utility_meaning',
            'verdict': 'reported',
            **utility_recall(api, library),
        }
    )
    verdict_set = {r['verdict'] for r in rows}
    if 'fail' in verdict_set:
        return rows, EXIT_BARS_MISSED
    return rows, EXIT_TOO_FEW if 'too_few' in verdict_set else 0


# ------------------------------------------------------------------ command line


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--ingest', action='store_true')
    mode.add_argument('--groups', action='store_true')
    ap.add_argument('--project', required=True)
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--coco', type=Path)
    ap.add_argument('--utility', type=Path)
    ap.add_argument('--coco-api-root')
    ap.add_argument('--utility-api-root')
    ap.add_argument('--groups-api-root')
    ap.add_argument('--verdicts', type=Path)
    return ap


def print_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row['verdict'] == 'not_measured':
            print(f'{row["bar"]}: not measured ({row["reason"]})')
        elif row['verdict'] == 'reported':
            print(f'{row["bar"]}: reported (k {row["k"]}, n {row["n"]})')
        else:
            note = f', {row["threshold"]}' if 'threshold' in row else ''
            print(
                f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {row["rate"]}, '
                f'upper95 {row["upper95"]:.4f}{note})'
            )


def main(argv: list[str] | None = None, api: Api | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not (args.coco and args.utility):
        ap.error('--coco and --utility are the local folders of the two public sets')
    roots = {'coco': args.coco, 'utility': args.utility}
    client = api or HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    args.work.mkdir(parents=True, exist_ok=True)
    if args.ingest:
        photos = list_sources(args.coco, args.utility)
        failed = ingest_sources(
            client,
            photos,
            {
                'coco': args.coco_api_root or str(args.coco),
                'utility': args.utility_api_root or str(args.utility),
            },
        )
        stored = [p for p in photos if p.get('image_id')]
        (args.work / 'library.json').write_text(json.dumps({'photos': stored}))
        print(json.dumps({'photos': len(stored), 'failed': len(failed)}))
        return report_ingest_failures(failed, len(photos))
    if args.groups:
        library = json.loads((args.work / 'library.json').read_text())['photos']
        groups = make_groups(client, library, roots, args.work)
        flat = [ph for g in groups for ph in g['photos']]
        failed = ingest(client, flat, args.groups_api_root or str(args.work / 'groups'), SOURCE)
        run_job(client, '/library/events/rebuild', {'scope': 'full'}, JOB_TIMEOUT_SECONDS)
        (args.work / 'groups.json').write_text(json.dumps(groups))
        print(json.dumps({'groups': len(groups), 'photos': len(flat), 'failed': len(failed)}))
        return report_ingest_failures(failed, len(flat))
    rows, code = run_score(client, args.work, roots, args.verdicts)
    print_rows(rows)
    return code


if __name__ == '__main__':
    sys.exit(main())
