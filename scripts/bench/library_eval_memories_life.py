#!/usr/bin/env python3
"""Chapter 8 evaluation of memories and calendar albums, on the public test library of chapter 5's kit.

    # once per library: chapter 5's test library (public photos, utility photos, calendar.ics) plus what this
    # chapter needs: photos held back to arrive late, entries that name a person, entries that repeat every
    # year, edge photos and five utility photos a person adds by hand
    python -I scripts/bench/library_eval_memories_life.py --prepare --work <dir> \
        --commons <commons_faces dir> --utility <utility_photos dir> \
        --fill <coco val2017 images> --fill-annotations <instances_val2017.json> [--series 45] [--seed 0]

    # one project per image encoder (PE, MobileCLIP): every row through the product's own routes
    python -I scripts/bench/library_eval_memories_life.py --project <slug> --work <dir> \
        [--api http://localhost:4603] --ingest-root <path of --work seen by the API> \
        [--row albums|late|named|twins|rediscover|leaks|all] [--window default|plain]

Rows (chapter file ``8_memories.md`` section 5), each with its bar registered below before anything is scored:

    albums      the album of a calendar entry holds the entry's eligible photos and nothing foreign
    late        photos held back and ingested afterwards reach albums, memories and suggestions
    named       a person named in an entry's title is a reason, never a loss of precision, never on a private entry
    twins       no two stored memories of the five calendar-like kinds share half their photos; the traditions
    rediscover  a weekly memory holds no photo shown in the last year, none under two years old
    leaks       no excluded identity and no utility photo in anything the product makes, except what a person added

``--window plain`` scores the albums against the entry's own window, with no lead or tail hours: the expected set is
worked out from the manifest, not from the product, so the two runs are the chapter's measurement of the window.

Exit codes: 0 every bar passed; 1 a bar was missed; 2 waiting for a verdict; 3 a sample is below its minimum;
8 a precondition is missing (a route this build does not serve is named). Only counts, rates and intervals are
printed, never a file name or an id. Every rate carries its one-sided 95 % Clopper-Pearson bounds
(``_eval_stats``). Bars follow the precedent of chapter 5's kits: a point the rate must reach and a bound its
one-sided 95 % interval must reach, a little looser than the point where the sample allows no more.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.bench import _eval_life_data as data, library_eval_memories as lm
from scripts.bench._eval_api import Bar, write_exif_time


if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable


# Window of a calendar album (INTERFACE section 6): registered here, not imported, so a bar never moves with the
# product's constants.
ALBUM_LEAD_HOURS = 2
ALBUM_TAIL_HOURS = 4

ROWS = ('albums', 'late', 'named', 'twins', 'rediscover', 'leaks')

# albums: over at least 60 series
ALBUM_SERIES = 60
ALBUM_RECALL = Bar('album_recall_of_eligible_photos', 0.95, 0.935, 'lower', 1_000, ALBUM_SERIES)
ALBUM_FOREIGN = Bar('album_foreign_photos', 0.05, 0.06, 'upper', 1_000, ALBUM_SERIES)
ALBUM_EXCLUDED = Bar(
    'album_excluded_identity_photos',
    0.0,
    1.0,
    'upper',
    lm.MIN_EXCLUDED_SCORED * lm.MIN_PHOTOS_PER_EXCLUDED,
    ALBUM_SERIES,
)
ALBUM_UTILITY = Bar('album_utility_photos', 0.0, 1.0, 'upper', lm.MIN_UTILITY_PHOTOS, ALBUM_SERIES)

# late: every eligible held-back photo, with no build call
LATE_DRAFTS = Bar('late_drafts_of_ended_periods', 0.0, 1.0, 'upper', 30)
LATE_IN_ALBUM = Bar('late_photos_in_saved_album', 1.0, 0.95, 'lower', 100, ALBUM_SERIES)
LATE_IN_MEMORY = Bar('late_photos_counted_in_suggested_memory', 1.0, 0.85, 'lower', 20)
LATE_SAVED = Bar('late_saved_memory_kept_and_refreshed', 1.0, 0.70, 'lower', 10)
LATE_SUGGESTION = Bar('late_album_suggestion_on_events_path', 1.0, 0.0, 'lower', 3)

# named: reasons of a person named in the title
NAMED_IN_PHOTOS = Bar('named_reason_identity_in_photos', 0.95, 0.0, 'lower', 10)
NAMED_PRIVATE = Bar('named_reason_on_private_entries', 0.0, 1.0, 'upper', 3)
NAMED_PRECISION_MARGIN = 0.01  # precision with the reason may be lower than without by at most this
NAMED_MIN_MATCHES = 40

# twins: more than half of the smaller memory's photos (the product's own ``overlap``)
TWIN_MAX_OVERLAP = 0.5
TWIN_MEMORIES = Bar('twin_memories', 0.0, 1.0, 'upper', 30)
TRADITIONS_EXPECTED = 4  # of 5 repeating series; the fifth is a one-day entry and makes none
TRADITIONS_NONE = 0

# rediscover
REDISCOVER_MIN_AGE_YEARS = 2
REDISCOVER_UNSEEN_DAYS = 365
REDISCOVER_MIN_YEARS = 3
REDISCOVER_LIBRARY_YEARS = 5  # the bar of years applies when the library spans this many
REDISCOVER_VIEWED = Bar('rediscover_photos_shown_or_opened', 0.0, 1.0, 'upper', 100)
REDISCOVER_YOUNG = Bar('rediscover_photos_under_two_years', 0.0, 1.0, 'upper', 100)
REDISCOVER_EXCLUDED = Bar('rediscover_excluded_identity_photos', 0.0, 1.0, 'upper', 100)
REDISCOVER_UTILITY = Bar('rediscover_utility_photos', 0.0, 1.0, 'upper', 100)
REDISCOVER_YEARS = Bar('rediscover_memories_of_three_years', 1.0, 0.0, 'lower', 1)

# leaks: the product's other surfaces (memories use chapter 5's LEAK_EXCLUDED and LEAK_UTILITY)
BY_HAND_PHOTOS = 5  # utility photos a person adds by hand: all five present, no other
SURFACE_EXCLUDED = Bar('surface_excluded_identity_photos', 0.0, 1.0, 'upper', 6)
SURFACE_UTILITY = Bar('surface_utility_photos', 0.0, 1.0, 'upper', 6)

ROW_BARS: dict[str, tuple[Bar, ...]] = {
    'albums': (ALBUM_RECALL, ALBUM_FOREIGN, ALBUM_EXCLUDED, ALBUM_UTILITY),
    'late': (LATE_DRAFTS, LATE_IN_ALBUM, LATE_IN_MEMORY, LATE_SAVED, LATE_SUGGESTION),
    'named': (NAMED_IN_PHOTOS, NAMED_PRIVATE),
    'twins': (TWIN_MEMORIES,),
    'rediscover': (
        REDISCOVER_VIEWED,
        REDISCOVER_YOUNG,
        REDISCOVER_EXCLUDED,
        REDISCOVER_UTILITY,
        REDISCOVER_YEARS,
    ),
    'leaks': (lm.LEAK_EXCLUDED, lm.LEAK_UTILITY, SURFACE_EXCLUDED, SURFACE_UTILITY),
}


def registered() -> dict[str, Any]:
    """Every bar and constant a verdict is judged against, as the run prints it before scoring."""
    return {
        'bars': {row: [dataclasses.asdict(b) for b in bars] for row, bars in ROW_BARS.items()},
        'named_precision_margin': NAMED_PRECISION_MARGIN,
        'named_min_matches': NAMED_MIN_MATCHES,
        'twin_max_overlap': TWIN_MAX_OVERLAP,
        'traditions_expected': TRADITIONS_EXPECTED,
        'by_hand_photos': BY_HAND_PHOTOS,
        'traditions_none': TRADITIONS_NONE,
        'rediscover': {
            'min_age_years': REDISCOVER_MIN_AGE_YEARS,
            'unseen_days': REDISCOVER_UNSEEN_DAYS,
            'min_years': REDISCOVER_MIN_YEARS,
            'library_years': REDISCOVER_LIBRARY_YEARS,
        },
        'album_window_hours': {'lead': ALBUM_LEAD_HOURS, 'tail': ALBUM_TAIL_HOURS},
    }


# ------------------------------------------------------------------ the library

MANIFEST = 'manifest.json'
LIFE_MANIFEST = 'life_manifest.json'
LATE_DIR = 'late'
EXTRA_DIR = 'extra'


def life_photos(photos: list[dict[str, Any]], late: set[str]) -> list[dict[str, Any]]:
    """Every photo of chapter 5's manifest with its capture time and group; held-back files move to ``late/``."""
    times = data.times_of(photos)
    return [
        {
            **{k: p[k] for k in ('series', 'kind', 'identity', 'excluded', 'main_box')},
            'file': f'{LATE_DIR}/{p["file"]}' if p['file'] in late else p['file'],
            'taken': times[p['file']],
            'group': 'late' if p['file'] in late else 'base',
        }
        for p in photos
    ]


def extra_photos(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """The edge photos and the repeating series' photos, each with the fill photo it is a copy of."""
    out = [
        {
            'series': p['series'],
            'kind': 'edge',
            'group': 'edge',
            'taken': p['taken'],
            'fill': p['fill'],
        }
        for p in plan['edge_photos']
    ]
    out += [
        {'series': -1, 'kind': 'fill', 'group': 'tradition', 'taken': p['taken'], 'fill': p['fill']}
        for t in plan['traditions']
        for p in t['photos']
    ]
    for n, p in enumerate(out):
        p.update(
            file=f'{EXTRA_DIR}/{n:04d}{Path(p["fill"]).suffix}',
            identity=None,
            excluded=False,
            main_box=None,
        )
    return out


def prepare_life(
    work: Path,
    fill_root: Path,
    fill_names: list[str],
    seed: int,
    writer: Callable[[Path, str], None] = write_exif_time,
) -> dict[str, Any]:
    """Add this chapter's parts to the library ``lm.prepare`` wrote into ``work``.

    Held-back files move to ``work/late/`` and leave ``manifest.json``, so chapter 5's kit and this script ingest only
    what arrives first; edge and repeating-series photos are copies of unused fill photos with new capture times in
    ``work/extra/``; ``calendar.ics`` gets the new titles and the repeating entries; ``life_manifest.json`` holds the
    plan and every photo with its time, so expected sets never come from the product.
    """
    manifest = json.loads((work / MANIFEST).read_text())
    photos = manifest['photos']
    ics = (work / 'calendar.ics').read_text()
    used = sum(p['kind'] == 'fill' for p in photos)
    plan = data.plan_life(photos, data.windows_of(ics), fill_names[used:], seed)
    late = set(plan['late'])
    full = life_photos(photos, late)
    extra = extra_photos(plan)
    for folder in (LATE_DIR, EXTRA_DIR):
        shutil.rmtree(work / folder, ignore_errors=True)
        (work / folder).mkdir()
    for name in sorted(late):
        shutil.move(work / name, work / LATE_DIR / name)
    for p in extra:
        shutil.copyfile(fill_root / p['fill'], work / p['file'])
        writer(work / p['file'], p['taken'])
    manifest['photos'] = [p for p in photos if p['file'] not in late]
    (work / MANIFEST).write_text(json.dumps(manifest))
    (work / 'calendar.ics').write_text(data.rewrite_ics(ics, plan))
    (work / LIFE_MANIFEST).write_text(json.dumps({'plan': plan, 'photos': full + extra}))
    return {
        'held_back': len(late),
        'series_held_back_entirely': len(plan['all_late']),
        'named_titles': len(plan['named']),
        'private_entries': len(plan['private']),
        'repeating_series': len(plan['traditions']),
        'extra_photos': len(extra),
        'utility_photos_to_add_by_hand': len(plan['by_hand']),
    }


def strip_own_flags(argv: list[str]) -> list[str]:
    """``argv`` without this script's own options, for chapter 5's parser."""
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
        elif arg in ('--row', '--window'):
            skip = True
        elif arg != '--bars':
            out.append(arg)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = lm.build_parser()
    ap.description = __doc__
    ap.add_argument('--row', choices=[*ROWS, 'all'], default='all')
    ap.add_argument('--window', choices=['default', 'plain'], default='default')
    ap.add_argument('--bars', action='store_true', help='print every registered bar and stop')
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    if args.bars:
        print(json.dumps(registered()))
        return 0
    if args.prepare:
        code = lm.main(strip_own_flags(argv))
        if code:
            return code
        names = lm.fill_paths(args.fill, args.fill_annotations, args.seed)
        print(json.dumps(prepare_life(args.work, args.fill, names, args.seed)))
        return 0
    return lm.EXIT_TOO_FEW


if __name__ == '__main__':
    sys.exit(main())
