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
        [--row albums|late|named|twins|rediscover|leaks|all] [--window default|plain] \
        --truth-jsonl <identity truth of the photos> [--placed-truth <validated truth file>] \
        [--faces <commons_faces.npz>]

Rows (chapter file ``8_memories.md`` section 5), each with its bar registered below before anything is scored:

    albums      the album of a calendar entry holds the entry's eligible photos and nothing foreign
    late        photos held back and ingested afterwards reach albums, memories and suggestions
    named       a person named in an entry's title is a reason, never a loss of precision, never on a private entry
    twins       no two stored memories of the five calendar-like kinds share half their photos; the traditions
    rediscover  a weekly memory holds no photo shown in the last year, none under two years old
    leaks       no excluded identity and no utility photo in anything the product makes, except what a person added

The exclusion rules come from the identity truth (``--truth-jsonl``: the identity's own face box decides the
person). ``--faces`` at scoring maps each named identity (``name_people``) to its person by the face most of its
photos hold (``memories_placed_truth.identity_main_boxes``), not by the face nearest the photo's centre; without
it the manifest's centre-face boxes are used and the run says so (``identity_to_person``).

The leak rows (``rediscover``, ``leaks``) follow chapter 5's verified-truth design (``memories_placed_truth``): a placed
photo of an excluded identity or with a utility label is only a SUSPECT, and it is a leak when ``--placed-truth <file>``
judges it one (``face`` for an excluded person, ``utility`` true). A photo the product itself flags (``excluded_by``, a
face of an excluded person) outside the manifest stays a direct leak. A run writes its suspects to ``<work>/placed_suspects.json``;
``--suspects --faces <npz> --out <dir>`` makes the contact sheets and ``--validate-suspects --filled <template> --out <truth>``
checks the filled template, both exactly as in ``library_eval_memories.py``. A row with suspects and no truth for
them prints "not measured (no verified truth ...)" and the run exits 8. The ``albums`` rows follow the same rule.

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
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    _eval_life_data as data,
    exclusion_truth as et,
    exclusion_truth_sheets as sheets,
    library_eval_memories as lm,
    memories_placed_truth as pt,
)
from scripts.bench._eval_api import (
    EXIT_PRECONDITION,
    JOB_POLL_SECONDS,
    TERMINAL,
    Bar,
    exit_code,
    ingest,
    judge,
    paged,
    refuse,
    report_ingest_failures,
    run_job,
    wait_job,
    write_exif_time,
)
from scripts.bench._eval_life_run import (
    JOB_TIMEOUT,
    LIFE_MANIFEST,
    MANIFEST,
    REDISCOVER_MIN_AGE_YEARS,
    LifeApi,
    Run,
    album_photo_ids,
    ensure_late,
    listing,
    memory_ids,
    prepare_run,
    routed,
    series_of_card,
    today,
)
from scripts.bench.library_eval_exclusion import main_face_person
from scripts.lib import api_auth
from src.domain.memory_scoring import overlap


if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable


# Window of a calendar album (INTERFACE section 6): registered here, not imported, so a bar never moves with the
# product's constants.
ALBUM_LEAD_HOURS = 2
ALBUM_TAIL_HOURS = 4

HOURS = {'default': (ALBUM_LEAD_HOURS, ALBUM_TAIL_HOURS), 'plain': (0, 0)}
ROWS = ('albums', 'late', 'named', 'twins', 'rediscover', 'leaks')

# albums: over at least 60 series
ALBUM_SERIES = 60
ALBUM_RECALL = Bar('album_recall_of_eligible_photos', 0.95, 0.935, 'lower', 1_000, ALBUM_SERIES)
ALBUM_FOREIGN = Bar('album_foreign_photos', 0.05, 0.06, 'upper', 1_000, ALBUM_SERIES)
# The two album leak bars are the memory leak bars (owner ruling of 27 Nov 2026, ``lm.LEAK_POINT_MAX``): a calendar
# album is a created output a person curates, filtered by the same created-output tests as a memory, so a leak is
# the same class of leak. Extended to albums by the coordinator's decision of 2 Dec 2026. The denominator is the
# photos placed in the saved albums, the basis of the memory rows, not the excluded or utility photos of the series.
ALBUM_EXCLUDED = Bar(
    'album_excluded_identity_photos',
    lm.LEAK_POINT_MAX,
    lm.LEAK_BOUND_MAX,
    'upper',
    lm.MIN_MEMORY_PHOTOS,
    ALBUM_SERIES,
)
ALBUM_UTILITY = Bar(
    'album_utility_photos',
    lm.LEAK_POINT_MAX,
    lm.LEAK_BOUND_MAX,
    'upper',
    lm.MIN_MEMORY_PHOTOS,
    ALBUM_SERIES,
)

# late: every eligible held-back photo, with no build call
LATE_DRAFTS = Bar('late_drafts_of_ended_periods', 0.0, 1.0, 'upper', 30)
# The albums' recall bar, over the eligible late photos after the judged truth: the bar proves late photos join
# live albums without a rebuild, and its misses are the album row's keep-out misses, which ``ALBUM_RECALL`` already
# bounds (coordinator decision of 2 Dec 2026).
LATE_IN_ALBUM = Bar(
    'late_photos_in_saved_album', ALBUM_RECALL.point, ALBUM_RECALL.bound, 'lower', 100, ALBUM_SERIES
)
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

# rediscover: the product makes one rediscover memory per ISO week of 24 photos (``selection.photos``), so a gate
# run holds one memory per encoder leg and the minimum is that memory (1 group, its 24 photos). The kit views a
# random half of the old photos before the build, so a broken unseen filter would show about 12 of 24 viewed;
# P(0 of 24 | broken) is about 6e-8 (0.5 ** 24), so one memory decides it. The gate requires both legs (pe and mc).
REDISCOVER_UNSEEN_DAYS = 365
REDISCOVER_MIN_YEARS = 3
REDISCOVER_LIBRARY_YEARS = 5  # the bar of years applies when the library spans this many
REDISCOVER_MIN_PHOTOS = 24
REDISCOVER_MIN_MEMORIES = 1
REDISCOVER_VIEWED = Bar(
    'rediscover_photos_shown_or_opened',
    0.0,
    1.0,
    'upper',
    REDISCOVER_MIN_PHOTOS,
    REDISCOVER_MIN_MEMORIES,
)
REDISCOVER_YOUNG = Bar(
    'rediscover_photos_under_two_years',
    0.0,
    1.0,
    'upper',
    REDISCOVER_MIN_PHOTOS,
    REDISCOVER_MIN_MEMORIES,
)
REDISCOVER_EXCLUDED = Bar(
    'rediscover_excluded_identity_photos',
    0.0,
    1.0,
    'upper',
    REDISCOVER_MIN_PHOTOS,
    REDISCOVER_MIN_MEMORIES,
)
REDISCOVER_UTILITY = Bar(
    'rediscover_utility_photos', 0.0, 1.0, 'upper', REDISCOVER_MIN_PHOTOS, REDISCOVER_MIN_MEMORIES
)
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
            'min_photos': REDISCOVER_MIN_PHOTOS,
            'min_memories': REDISCOVER_MIN_MEMORIES,
            'unseen_days': REDISCOVER_UNSEEN_DAYS,
            'min_years': REDISCOVER_MIN_YEARS,
            'library_years': REDISCOVER_LIBRARY_YEARS,
        },
        'album_window_hours': {'lead': ALBUM_LEAD_HOURS, 'tail': ALBUM_TAIL_HOURS},
    }


# ------------------------------------------------------------------ the library

LATE_DIR = 'late'
EXTRA_DIR = 'extra'


def life_photos(photos: list[dict[str, Any]], late: set[str]) -> list[dict[str, Any]]:
    """Every photo of chapter 5's manifest with its capture time and group; held-back files move to ``late/``."""
    times = data.times_of(photos)
    return [
        {
            **{k: p[k] for k in ('series', 'kind', 'identity', 'excluded', 'main_box')},
            'path': p.get('path'),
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


# ------------------------------------------------------------------ the run against the API


def albums_of(run: Run) -> list[int]:
    """The series whose entry is public and whose photos are in the library at the first import."""
    skip = {*run.plan['private'], *run.plan['all_late']}
    return [k for k in sorted(run.entries) if k not in skip and k in run.windows]


class AlbumCount:
    """Micro counts of one pass over the albums."""

    def __init__(self) -> None:
        self.expected = self.hit = self.foreign = self.present = 0
        self.direct = 0
        self.suspects: list[pt.Suspect] = []

    def add(self, run: Run, series: int, present: set[str]) -> None:
        by_id = run.by_id()
        exp = data.expected_files(run.photos, series, run.windows[series], run.hours, late=False)
        exp_ids = {p['image_id'] for p in run.photos if p['file'] in exp}
        self.expected += len(exp_ids)
        self.present += len(present)
        found, direct = lm.placed_suspects(
            run.api, list(by_id.values()), run.persons, Counter(present)
        )
        self.suspects += found
        self.direct += direct
        suspect_ids = {s.image_id for s in found}
        for image_id in present - suspect_ids:
            if image_id in exp_ids:
                self.hit += 1
            else:
                self.foreign += 1


def row_albums(run: Run) -> list[dict[str, Any]]:
    api, count = run.api, AlbumCount()
    made: dict[str, str] = {}
    series = albums_of(run)
    for k in series:
        body = {'calendar_event_id': run.entries[k]['calendar_event_id'], 'mode': 'sync'}
        album = routed('POST calendar/albums', partial(api.post, '/library/calendar/albums', body))
        if album['state'] != 'saved':
            album = api.post(f'/library/calendar/albums/{album["smart_album_id"]}/save', {})
        made[str(k)] = album['smart_album_id']
        count.add(run, k, album_photo_ids(api, album['smart_album_id']))
    run.plan['albums'] = made
    run.save()
    n = len(series)
    rows = [
        judge(ALBUM_RECALL, count.hit, count.expected, n),
        judge(ALBUM_FOREIGN, count.foreign, count.present, n),
        verified(run, ALBUM_EXCLUDED, pt.EXCLUDED, count.suspects, count.direct, count.present, n),
    ]
    rows.append(
        verified(run, ALBUM_UTILITY, pt.UTILITY, count.suspects, 0, count.present, n)
        if run.meanings_on
        else {'bar': ALBUM_UTILITY.name, 'verdict': 'not_measured', 'reason': 'meanings off'}
    )
    return [{**r, 'window': 'plain' if run.hours == (0, 0) else 'default'} for r in rows]


# ------------------------------------------------------------------ row late

SAVED_MEMORIES = 12  # memories a person saves, edits and later refreshes
EVENT_KIND = 'event'


def eligible_late(run: Run, series: int) -> list[dict[str, Any]]:
    return [
        p for p in run.photos if p['series'] == series and p['group'] == 'late' and data.eligible(p)
    ]


def suggested_series(run: Run) -> set[int]:
    """The held-back series whose entry has a suggested album now (the card is searched for the entry's id)."""
    cards = routed('GET calendar/albums', partial(listing, run.api, '/library/calendar/albums'))
    text = json.dumps(cards)
    return {k for k in run.plan['all_late'] if run.entries[k]['calendar_event_id'] in text}


def pick_added(run: Run, series: int, held: set[str], used: set[str]) -> str:
    """A photo of another series the product does not flag (``excluded_by`` empty), not in the memory already,
    one no other saved memory got when there is one: a flagged photo is filtered out of an add."""
    pool: list[str] = [
        p['image_id']
        for p in run.with_group('base')
        if p['series'] != series
        and data.eligible(p)
        and p.get('image_id')
        and p['image_id'] not in held
    ]
    for image_id in [*(i for i in pool if i not in used), *(i for i in pool if i in used)]:
        if not run.api.get(f'/library/photos/{image_id}')['excluded_by']:
            return image_id
    raise SystemExit(f'no photo of another series is free of a rule to add to series {series}')


def edit_saved(
    run: Run, card: dict[str, Any], n: int, series: int, used: set[str]
) -> dict[str, Any]:
    """Save a memory, rename it, take a photo out and put one of another series in; what must survive a refresh.

    The add must register (``n_added`` of ``GET {L}/memories/{id}`` rises): an add the product filters would
    leave a memory that never held the photo the refresh is checked for."""
    api, path = run.api, f'/library/memories/{card["memory_id"]}'
    detail = api.get(path)
    title = f'Kept {n}'
    api.patch(path, {'title': title, 'state': 'saved', 'expected_revision': detail['revision']})
    removed = memory_ids(detail)[0]
    api.post(f'{path}/photos/remove', {'image_ids': [removed]})
    added = pick_added(run, series, set(memory_ids(detail)), used)
    used.add(added)
    routed('POST memories/photos', partial(api.post, f'{path}/photos', {'image_ids': [added]}))
    after = api.get(path)
    if after['n_added'] <= detail['n_added']:
        raise SystemExit(
            f'the photo added to saved memory {n} did not register (n_added unchanged)'
        )
    return {
        'memory_id': card['memory_id'],
        'series': series,
        'title': title,
        'removed': removed,
        'added': added,
        'count': after['photo_count'],
    }


def track_memories(run: Run, ready: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The memories of series that will get late photos: the first few saved and edited, the rest left suggested."""
    saved: list[dict[str, Any]] = []
    suggested: list[dict[str, Any]] = []
    used: set[str] = set()
    for card in ready:
        k = series_of_card(card)
        if card['kind'] != EVENT_KIND or card['state'] != 'suggested' or k is None:
            continue
        if not eligible_late(run, k):
            continue
        if len(saved) < SAVED_MEMORIES:
            saved.append(edit_saved(run, card, len(saved), k, used))
        else:
            suggested.append({'series': k})
    return {'saved': saved, 'suggested': suggested}


def judged_out(run: Run, photo: dict[str, Any]) -> bool:
    """The checker's truth (``--placed-truth``) rules the photo is an excluded person's or itself a utility photo."""
    truth = run.truth or {}
    return (
        truth.get((photo['file'], pt.EXCLUDED)) == et.FACE
        or truth.get((photo['file'], pt.UTILITY)) is True
    )


def late_suspect(run: Run, photo: dict[str, Any]) -> pt.Suspect:
    """A late photo missing from its album, for the judge's sheets: an excluded person's when the product flags
    it (a covering rule, a face of an excluded person), else a utility photo (the keep-out band)."""
    flagged = lm.product_flags(run.api, photo['image_id'], run.persons)
    return pt.Suspect(photo['image_id'], photo['file'], pt.EXCLUDED if flagged else pt.UTILITY, 1)


def late_in_albums(run: Run) -> dict[str, Any]:
    """The eligible late photos are in their album at the albums' recall bar, less what the judged truth rules out.

    A late photo missing from its album is a suspect on the judge's sheets and stays expected until the truth
    rules it a utility photo or an excluded person's (the albums row's rule); misses with no judgement make
    a failing row ``unverified`` (the run exits 8), never a verdict."""
    hit = wanted = unjudged = 0
    truth = run.truth or {}
    for series, album_id in run.plan['albums'].items():
        present = album_photo_ids(run.api, album_id)
        for photo in eligible_late(run, int(series)):
            if photo['image_id'] not in present:
                suspect = late_suspect(run, photo)
                run.suspects.append(suspect)
                if judged_out(run, photo):
                    continue
                unjudged += (suspect.file, suspect.question) not in truth
            else:
                hit += 1
            wanted += 1
    row = judge(LATE_IN_ALBUM, hit, wanted, len(run.plan['albums']))
    if row['verdict'] == 'fail' and unjudged:
        return {
            'bar': LATE_IN_ALBUM.name,
            'verdict': 'unverified',
            'reason': f'no verified truth for {unjudged} suspects',
        }
    return row


def counted_late(run: Run, series: int) -> list[str]:
    """The late photos the product counts for a series' memory: eligible, not flagged by the product, not ruled out."""
    return [
        p['image_id']
        for p in eligible_late(run, series)
        if not judged_out(run, p) and not lm.product_flags(run.api, p['image_id'], run.persons)
    ]


def late_reachable(api: Any, path: str, held: set[str], wanted: list[str]) -> bool:
    """Every wanted photo is a member of the memory or among its ``GET .../candidates`` (its pool it did not pick)."""
    missing = set(wanted) - held
    if not missing:
        return True
    return missing <= {c['image_id'] for c in listing(api, f'{path}/candidates')}


def product_new(run: Run, memory_id: str, series: int) -> list[dict[str, Any]]:
    """The late photos of a series that the product counts as new for a saved memory: its candidates of the
    series with no served mark and no flag of an excluded person (the product's ``n_new_photos`` rule)."""
    late = {
        p['image_id']: p
        for p in run.with_group('late')
        if p['series'] == series and p.get('image_id')
    }
    return [
        late[c['image_id']]
        for c in listing(run.api, f'/library/memories/{memory_id}/candidates')
        if c['image_id'] in late
        and c.get('mark') is None
        and not lm.product_flags(run.api, c['image_id'], run.persons)
    ]


def judge_counted(run: Run, counted: list[dict[str, Any]]) -> None:
    """A late photo the product counts that the manifest calls ineligible goes to the judge's sheets: whether the
    product should have kept it out is a leak question (the album and memory bars), not a lifecycle one."""
    unlabelled = [p for p in counted if not data.eligible(p)]
    found, _ = lm.placed_suspects(
        run.api, unlabelled, run.persons, Counter(p['image_id'] for p in unlabelled)
    )
    run.suspects += found


def saved_kept(
    run: Run, t: dict[str, Any], cards: dict[str, dict[str, Any]], wanted: list[str]
) -> bool:
    """A saved memory is unchanged by the build, counts the late photos the product counts, and after refresh
    has no new photos, keeps the edits and holds or offers every late photo.

    ``n_new_photos`` is compared with what the product counts (``product_new``), not with the manifest's labels:
    where the two differ the photo is a suspect for the judge (``judge_counted``), not a lifecycle failure."""
    api, path = run.api, f'/library/memories/{t["memory_id"]}'
    card = cards.get(t['memory_id'], {})
    counted = product_new(run, t['memory_id'], t['series'])
    judge_counted(run, counted)
    if card.get('photo_count') != t['count'] or card.get('n_new_photos') != len(counted):
        return False
    ref = routed('POST memories/refresh', partial(api.post, f'{path}/refresh', {}))
    if wait_job(api, ref['id'], JOB_TIMEOUT) != 'completed':
        return False
    after = api.get(path)
    ids = set(memory_ids(after))
    return (
        after.get('n_new_photos') == 0
        and after['title'] == t['title']
        and t['removed'] not in ids
        and t['added'] in ids
        and late_reachable(api, path, ids, wanted)
    )


def suggested_holds(
    run: Run, cards: dict[str, dict[str, Any]], series: int, wanted: list[str]
) -> bool:
    """The rebuilt suggested memory of the series holds or offers every late photo the product counts."""
    for card in cards.values():
        if (
            card['kind'] == EVENT_KIND
            and card['state'] == 'suggested'
            and series_of_card(card) == series
        ):
            path = f'/library/memories/{card["memory_id"]}'
            return late_reachable(run.api, path, set(memory_ids(run.api.get(path))), wanted)
    return False


def meanings_build_jobs(api: Any) -> list[dict[str, Any]]:
    """The project's ``library_meanings_build`` jobs (served ``GET /jobs``, ``JobPage`` of ``JobView``), newest first."""
    return list(api.get('/jobs', kind='library_meanings_build', limit=50)['items'])


def wait_meanings_built(api: Any, since: datetime, timeout: float) -> bool:
    """Wait, bounded, until a meanings build that started at or after ``since`` has ended and none is queued or running.

    ``since`` is the moment the late ingest returned, so the build waited for saw every late photo (a build that
    started during the ingest ends before the last photos are stored and the next slot takes the rest). The row
    never starts a build (the bar says "with no rebuild"); False when ``timeout`` passes first."""
    deadline = time.monotonic() + timeout
    while True:
        jobs = meanings_build_jobs(api)
        after = any(
            j['status'] in TERMINAL
            and j['started_at'] is not None
            and datetime.fromisoformat(j['started_at']) >= since
            for j in jobs
        )
        if after and all(j['status'] in TERMINAL for j in jobs):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(JOB_POLL_SECONDS)


def timed_out(bars: tuple[Bar, ...]) -> list[dict[str, Any]]:
    return [{'bar': b.name, 'verdict': 'fail', 'reason': 'timeout'} for b in bars]


def row_late(run: Run) -> list[dict[str, Any]]:
    api = run.api
    late = run.with_group('late')
    if 'albums' not in run.plan:
        refuse('row late needs the albums row first: it reads the albums that row saved')
    if any(p.get('image_id') for p in late):
        refuse('the held-back photos are already in this library: use a fresh project for row late')
    drafts = routed(
        'GET memories?stage=draft',
        partial(listing, api, '/library/memories', stage='draft'),
        (422,),
    )
    if any(c.get('stage') != 'draft' for c in drafts):
        refuse(
            'GET memories?stage=draft does not filter by stage in this build: this row needs stage 1'
        )
    ready = listing(api, '/library/memories')
    rows = [judge(LATE_DRAFTS, len(drafts), len(drafts) + len(ready), 0)]
    before = suggested_series(run)
    tracked = track_memories(run, ready)
    failed = ingest(api, late, run.root, lm.SOURCE)
    ingested = today()
    run.save()
    if failed:
        raise SystemExit(report_ingest_failures(failed, len(late)))
    if not wait_meanings_built(api, ingested, JOB_TIMEOUT):
        return rows + timed_out(ROW_BARS['late'][1:])
    rows.append(late_in_albums(run))
    run_job(api, '/library/events/rebuild', {'scope': 'full'}, JOB_TIMEOUT)
    ok = (set(run.plan['all_late']) - before) & suggested_series(run)
    rows.append(judge(LATE_SUGGESTION, len(ok), len(run.plan['all_late']), 0))
    if not wait_meanings_built(api, ingested, JOB_TIMEOUT):
        return rows + timed_out((LATE_IN_MEMORY, LATE_SAVED))
    run_job(api, '/library/memories/build', {}, JOB_TIMEOUT)
    cards = {c['memory_id']: c for c in listing(api, '/library/memories')}
    wanted = {
        t['series']: counted_late(run, t['series']) for kind in tracked.values() for t in kind
    }
    held = [
        suggested_holds(run, cards, t['series'], wanted[t['series']]) for t in tracked['suggested']
    ]
    rows.append(judge(LATE_IN_MEMORY, sum(held), len(held), 0))
    kept = [saved_kept(run, t, cards, wanted[t['series']]) for t in tracked['saved']]
    rows.append(judge(LATE_SAVED, sum(kept), len(kept), 0))
    return rows


# ------------------------------------------------------------------ rows named and twins

NAMED_REASON = 'Named in the title'
TWIN_KINDS = ('calendar', 'birthday', 'holiday', 'trip', 'event')


def series_matches(run: Run) -> list[tuple[int, dict[str, Any]]]:
    """Every suggested or accepted match of a series' entry, with its series."""
    out = []
    for state in ('suggested', 'accepted'):
        for m in paged(run.api, '/library/calendar/matches', 'matches', state=state):
            k = data.series_index(date.fromisoformat(m['calendar_event']['start'][:10]))
            if k in run.windows:
                out.append((int(k), m))
    return out


def precision(run: Run, matches: list[tuple[int, dict[str, Any]]]) -> tuple[int, int]:
    """Matches whose event starts the day of the entry's series, and all matches."""
    day = {k: w[0].date().isoformat() for k, w in run.windows.items()}
    right = sum(m['library_event']['start_local'][:10] == day[k] for k, m in matches)
    return right, len(matches)


def has_reason(match: dict[str, Any]) -> bool:
    return any(r['label'] == NAMED_REASON for r in match['reasons'])


def name_people(run: Run) -> int:
    """Name the people of the identities the plan puts in titles; the number of people that exist to name."""
    api, base, named = run.api, run.with_group('base'), 0
    for identity, label in sorted(run.plan['labels'].items()):
        person, _ = main_face_person(api, [p for p in base if p['identity'] == identity])
        if person is not None:
            revision = api.get(f'/library/people/{person}')['revision']
            api.patch(f'/library/people/{person}', {'name': label, 'expected_revision': revision})
            named += 1
    return named


def reason_rows(run: Run, matches: list[tuple[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    """The identity named in the title is in the photos for at least 0.95 of the reasons; none on a private entry."""
    in_photos = {
        (p['series'], p['identity']) for p in run.photos if p['identity'] and not p['excluded']
    }
    reasons = [(k, m) for k, m in matches if has_reason(m)]
    right = sum((k, run.plan['named'].get(str(k))) in in_photos for k, _ in reasons)
    private = {k for k in run.plan['private'] if str(k) in run.plan['named']}
    on_private = [(k, m) for k, m in matches if k in private]
    return [
        judge(NAMED_IN_PHOTOS, right, len(reasons), 0),
        judge(NAMED_PRIVATE, sum(has_reason(m) for _, m in on_private), len(on_private), 0),
    ]


def row_named(run: Run) -> list[dict[str, Any]]:
    ensure_late(run)
    api = run.api
    right_before, n_before = precision(run, series_matches(run))
    name_people(run)
    run_job(api, '/library/events/rebuild', {'scope': 'full'}, JOB_TIMEOUT)
    after = series_matches(run)
    right_after, n_after = precision(run, after)
    without = right_before / n_before if n_before else None
    with_reason = right_after / n_after if n_after else None
    enough = min(n_before, n_after) >= NAMED_MIN_MATCHES
    kept = (
        enough
        and with_reason is not None
        and with_reason >= (without or 0) - NAMED_PRECISION_MARGIN
    )
    precision_row = {
        'bar': 'named_match_precision_not_lower',
        'verdict': 'too_few' if not enough else ('pass' if kept else 'fail'),
        'matches_before': n_before,
        'matches_after': n_after,
        'precision_without_reason': without,
        'precision_with_reason': with_reason,
        'margin': NAMED_PRECISION_MARGIN,
    }
    return [precision_row, *reason_rows(run, after)]


def twin_memories(memories: list[dict[str, Any]]) -> int:
    """Memories that share more than ``TWIN_MAX_OVERLAP`` of the smaller one's photos with another."""
    ids: dict[str, int] = {}
    sets = [frozenset(ids.setdefault(i, len(ids)) for i in m['photos']) for m in memories]
    owners: defaultdict[int, list[int]] = defaultdict(list)
    for n, photos in enumerate(sets):
        for photo in photos:
            owners[photo].append(n)
    pairs = {(a, b) for found in owners.values() for a in found for b in found if a < b}
    twins = {n for a, b in pairs if overlap(sets[a], sets[b]) > TWIN_MAX_OVERLAP for n in (a, b)}
    return len(twins)


def tradition_row(run: Run) -> dict[str, Any]:
    """The four repeating series make a tradition memory titled by their entry; the one-day series makes none."""
    cards = routed(
        'GET memories?kind=tradition',
        partial(listing, run.api, '/library/memories', kind='tradition'),
        (422,),
    )
    if any(c['kind'] != 'tradition' for c in cards):
        refuse(
            'GET memories?kind=tradition does not filter by kind in this build: this row needs stage 2'
        )
    titles = ' | '.join(c['title'].lower() for c in cards)
    found = sum(
        t['summary'].lower() in titles for t in run.plan['traditions'] if t['spec'] != 'oneday'
    )
    one_day = sum(
        t['summary'].lower() in titles for t in run.plan['traditions'] if t['spec'] == 'oneday'
    )
    ok = found == TRADITIONS_EXPECTED and one_day == TRADITIONS_NONE
    return {
        'bar': 'tradition_memories',
        'verdict': 'pass' if ok else 'fail',
        'found': found,
        'expected': TRADITIONS_EXPECTED,
        'one_day_series_found': one_day,
    }


def row_twins(run: Run) -> list[dict[str, Any]]:
    ensure_late(run)
    memories = [m for m in lm.memories_with_photos(run.api) if m['kind'] in TWIN_KINDS]
    return [judge(TWIN_MEMORIES, twin_memories(memories), len(memories), 0), tradition_row(run)]


# ------------------------------------------------------------------ rows rediscover and leaks

URL_ID = re.compile(r'/(?:photos|images)/([0-9a-f]{32})/')  # an image id is 32 hex characters


def image_ids_in(doc: Any) -> set[str]:
    """Every image id an answer carries: values of an ``image_id`` key and ids inside ``/photos/<id>/`` and ``/images/<id>/`` addresses.

    The surfaces of this chapter (today card, album suggestions) are read without knowing their field names, so
    a cover or a tile counts wherever it sits.
    """
    if isinstance(doc, dict):
        own = {v for k, v in doc.items() if k == 'image_id' and isinstance(v, str)}
        return own.union(*(image_ids_in(v) for k, v in doc.items() if k != 'image_id'))
    if isinstance(doc, list):
        return set().union(*(image_ids_in(v) for v in doc))
    return set(URL_ID.findall(doc)) if isinstance(doc, str) else set()


def placed_in(memories: list[dict[str, Any]]) -> list[str]:
    return [i for m in memories for i in m['photos']]


def verified(
    run: Run,
    bar: Bar,
    question: str,
    suspects: list[pt.Suspect],
    direct: int,
    placed: int,
    groups: int,
) -> dict[str, Any]:
    """A leak bar's row from the placed suspects of ``question`` and the run's verified truth.

    A suspect is a photo the manifest labels (an excluded identity, a utility label) or the product flags; it is
    a leak only when ``run.truth`` judges it one (``face`` for excluded, ``utility`` true). ``direct`` placements
    are flagged by the product and cannot be judged, so they count. A suspect with no judgement is ``unverified``."""
    mine = [s for s in suspects if s.question == question]
    run.suspects += mine
    is_hit = (lambda v: v == et.FACE) if question == pt.EXCLUDED else bool
    return pt.verified_row(bar, mine, run.truth, placed, groups, direct, is_hit)


def marked(run: Run, by_hand: set[str]) -> list[dict[str, Any]]:
    """The photos with an image id; the ones a person added by hand are no utility suspects (kind ``hand``)."""
    return [
        {**p, 'kind': 'hand'} if p['image_id'] in by_hand else p
        for p in run.photos
        if p.get('image_id')
    ]


def row_rediscover(run: Run) -> list[dict[str, Any]]:
    ensure_late(run)
    api, by_id = run.api, run.by_id()
    cutoff = today() - timedelta(days=365 * REDISCOVER_MIN_AGE_YEARS)
    viewed = set(run.plan['viewed'])  # posted by ``prepare_run`` before any memories build
    run_job(api, '/library/memories/build', {}, JOB_TIMEOUT)
    memories = [m for m in lm.memories_with_photos(api) if m['kind'] == 'rediscover']
    placed = placed_in(memories)
    known = [by_id[i] for i in placed if i in by_id]
    n, groups = len(placed), len(memories)
    suspects, direct = lm.placed_suspects(api, list(by_id.values()), run.persons, Counter(placed))
    rows = [
        judge(REDISCOVER_VIEWED, sum(i in viewed for i in placed), n, groups),
        judge(
            REDISCOVER_YOUNG, sum(data.parse_taken(p['taken']) >= cutoff for p in known), n, groups
        ),
        verified(run, REDISCOVER_EXCLUDED, pt.EXCLUDED, suspects, direct, n, groups),
        verified(run, REDISCOVER_UTILITY, pt.UTILITY, suspects, 0, n, groups),
    ]
    years = {data.parse_taken(p['taken']).year for p in run.photos}
    if len(years) < REDISCOVER_LIBRARY_YEARS:
        return [
            *rows,
            {
                'bar': REDISCOVER_YEARS.name,
                'verdict': 'not_measured',
                'reason': 'library spans fewer years',
            },
        ]
    wide = sum(
        len({data.parse_taken(by_id[i]['taken']).year for i in m['photos'] if i in by_id})
        >= REDISCOVER_MIN_YEARS
        for m in memories
    )
    return [*rows, judge(REDISCOVER_YEARS, wide, groups, groups)]


def surface_rows(run: Run, by_hand: set[str]) -> list[dict[str, Any]]:
    """Featured photos, today's card and the album suggestions: no excluded identity, no utility photo."""
    api = run.api
    answers = [
        api.get('/library/featured'),
        routed('GET today', partial(api.get, '/library/today')),
        routed('GET calendar/albums', partial(listing, api, '/library/calendar/albums')),
    ]
    ids = {i for a in answers for i in image_ids_in(a)}
    suspects, direct = lm.placed_suspects(api, marked(run, by_hand), run.persons, Counter(ids))
    rows = [verified(run, SURFACE_EXCLUDED, pt.EXCLUDED, suspects, direct, len(ids), 0)]
    if run.meanings_on:
        return [*rows, verified(run, SURFACE_UTILITY, pt.UTILITY, suspects, 0, len(ids), 0)]
    return [
        *rows,
        {'bar': SURFACE_UTILITY.name, 'verdict': 'not_measured', 'reason': 'meanings off'},
    ]


def row_leaks(run: Run) -> list[dict[str, Any]]:
    """Memories (chapter 5's rows, judged by ``run.truth``), the five photos added by hand, every other surface."""
    ensure_late(run)
    api = run.api
    by_hand = {
        p['image_id'] for p in run.photos if p['file'] in run.plan['by_hand'] and p.get('image_id')
    }
    target = listing(api, '/library/memories')[0]['memory_id']
    body = {'image_ids': sorted(by_hand)}
    routed('POST memories/photos', partial(api.post, f'/library/memories/{target}/photos', body))
    result = lm.score(api, marked(run, by_hand), run.persons, run.truth)[0]
    run.suspects += [pt.Suspect(**s) for s in result['suspects']]
    rows = result['bars']
    present = len(by_hand & set(placed_in(lm.memories_with_photos(api))))
    exact = len(by_hand) == BY_HAND_PHOTOS and present == BY_HAND_PHOTOS
    return [
        *rows,
        {
            'bar': 'by_hand_photos_present',
            'verdict': 'pass' if exact else 'fail',
            'present': present,
            'expected': BY_HAND_PHOTOS,
        },
        *surface_rows(run, by_hand),
    ]


ROW_FUNCS: dict[str, Callable[[Run], list[dict[str, Any]]]] = {
    'albums': row_albums,
    'late': row_late,
    'named': row_named,
    'twins': row_twins,
    'rediscover': row_rediscover,
    'leaks': row_leaks,
}


def print_row(row: dict[str, Any]) -> None:
    """One line per verdict: the bar, the verdict, the count, the rate and its bounds (never an id or a name)."""
    if row.get('reason') in ('row_error', 'timeout'):
        print(f'{row["bar"]}: absent ({row["reason"]})')
    elif row['verdict'] in ('not_measured', 'unverified'):
        print(f'{row["bar"]}: not measured ({row["reason"]})')
    elif 'k' in row:
        rate = 'n/a' if row['rate'] is None else f'{row["rate"]:.4f}'
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {rate}, '
            f'lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f}, groups {row["identities"]})'
        )
    else:
        print(f'{row["bar"]}: {json.dumps({k: v for k, v in row.items() if k != "bar"})}')


def score_row(name: str, run: Run) -> list[dict[str, Any]]:
    """Run one row and print its lines the moment it is scored, so a later failure loses none of them.

    A row that raises (a job that never finished, a route that failed) prints a ``row_error`` line and one
    ``absent`` line per bar of the row; the verdict ``fail`` keeps the exit code non-zero and the next row
    still runs. A ``SystemExit`` with an exit code (a refusal of a missing precondition) is not caught; one
    with a message (a job that outlived its timeout) is a row error."""
    try:
        scored = ROW_FUNCS[name](run)
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not isinstance(exc.code, str):
            raise
        print(f'row_error: {name}: {type(exc).__name__}: {exc}')
        scored = [
            {'bar': bar, 'verdict': 'fail', 'reason': 'row_error'}
            for bar in [b.name for b in ROW_BARS[name]]
            + (['by_hand_photos_present'] if name == 'leaks' else [])
        ]
    for row in scored:
        print_row(row)
    return scored


def identity_boxes(args: argparse.Namespace) -> dict[str, list[float] | None] | None:
    """The identities' own face boxes by reference (``pt.identity_main_boxes``) when ``--faces`` names the stored
    extraction; None keeps the manifest's centre-face boxes, which map an identity to the wrong person when a
    bystander sits at the centre of most of its photos."""
    if args.faces is None:
        return None
    if not args.faces.is_file():
        refuse(f'--faces {args.faces} is not a file: the identities cannot be mapped to people')
    photos = json.loads((args.work / LIFE_MANIFEST).read_text())['photos']
    return pt.identity_main_boxes(args.faces, photos)


def run_rows(args: argparse.Namespace, api: Any | None = None) -> int:
    truth = load_truth(args.placed_truth)
    identity_truth = load_identity_truth(args)
    client = api or LifeApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    print(json.dumps(registered()))
    boxes = identity_boxes(args)
    print(
        json.dumps(
            {'identity_to_person': 'reference_faces' if boxes is not None else 'centre_face'}
        )
    )
    run = prepare_run(
        client,
        args.work,
        args.ingest_root or str(args.work),
        HOURS[args.window],
        identity_truth,
        boxes,
    )
    run.truth = truth
    rows: list[dict[str, Any]] = []
    for name in ROWS if args.row == 'all' else (args.row,):
        if name in ROW_FUNCS:
            rows += score_row(name, run)
    suspects = merged(run.suspects)
    pt.write_suspects(args.work, suspects)
    print(
        json.dumps(
            {'placed_suspects': {q: sum(s.question == q for s in suspects) for q in pt.QUESTIONS}}
        )
    )
    code = exit_code(rows)
    if code == 0 and any(r['verdict'] == 'unverified' for r in rows):
        code = EXIT_PRECONDITION
    return code


def suspects_step(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """``lm``'s sheets step for this library: late and extra photos get their face boxes from the stored extraction.

    A photo's boxes come from the extraction by the source ``path`` that ``life_manifest.json`` keeps; a photo with no
    entry there (a fill photo, or a library prepared before the path was kept) is drawn without boxes, and the sheet
    note (``rules.txt``) says how many excluded suspects those are."""
    if not (args.work and args.faces and args.out):
        ap.error('--suspects needs --work, --faces (the stored face extraction) and --out')
    found = sheets.faces_by_file(args.faces)
    photos = json.loads((args.work / LIFE_MANIFEST).read_text())['photos']
    faces = {p['file']: found[p['path']] for p in photos if p.get('path') in found}
    suspects = pt.read_suspects(args.work)
    count = pt.write_sheets(suspects, args.work, faces, args.out, args.per_sheet)
    bare = sum(s.question == pt.EXCLUDED and s.file not in faces for s in suspects)
    with (args.out / 'rules.txt').open('a') as note:
        note.write(
            f'face boxes are absent for {bare} of the excluded suspects (not in the stored extraction): '
            'look at the whole photo\n'
        )
    print(json.dumps({**count, 'excluded_without_boxes': bare}))
    return 0


def load_truth(path: Path | None) -> pt.Truth | None:
    if path is None:
        return None
    try:
        return pt.load(path)
    except et.TruthError as bad:
        refuse(bad.sentence())


def load_identity_truth(args: argparse.Namespace) -> dict[str, et.Truth]:
    """The identity truth of every photo of the life manifest (``--truth-jsonl``), which decides the rules."""
    if not args.truth_jsonl:
        refuse(
            'no scoring without the identity truth file of the photos: pass --truth-jsonl '
            '(exclusion_truth.py)'
        )
    photos = json.loads((args.work / LIFE_MANIFEST).read_text())['photos']
    try:
        return et.load_truth(args.truth_jsonl, photos, lambda f: et.oriented_size(args.work / f))
    except et.TruthError as bad:
        refuse(bad.sentence())


def merged(suspects: list[pt.Suspect]) -> list[pt.Suspect]:
    """One suspect per photo and question, the placements of every row added up (the sheets step reads these)."""
    total: Counter[tuple[str, str, str]] = Counter()
    for s in suspects:
        total[(s.image_id, s.file, s.question)] += s.placements
    return [pt.Suspect(i, f, q, n) for (i, f, q), n in sorted(total.items())]


def build_parser() -> argparse.ArgumentParser:
    ap = lm.build_parser()
    ap.description = __doc__
    ap.add_argument('--row', choices=[*ROWS, 'all'], default='all')
    ap.add_argument('--window', choices=['default', 'plain'], default='default')
    ap.add_argument('--bars', action='store_true', help='print every registered bar and stop')
    return ap


def main(argv: list[str] | None = None, api: Any | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    if args.bars:
        print(json.dumps(registered()))
        return 0
    if args.suspects:
        return suspects_step(build_parser(), args)
    if args.ratings or args.validate_suspects:
        return lm.main(strip_own_flags(argv))
    if args.prepare:
        code = lm.main(strip_own_flags(argv))
        if code:
            return code
        names = lm.fill_paths(args.fill, args.fill_annotations, args.seed)
        print(json.dumps(prepare_life(args.work, args.fill, names, args.seed)))
        return 0
    if not args.project or not args.work:
        build_parser().error('scoring needs --project and --work')
    return run_rows(args, api)


if __name__ == '__main__':
    sys.exit(main())
