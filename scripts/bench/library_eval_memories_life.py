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
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _eval_life_data as data, library_eval_memories as lm
from scripts.bench._eval_api import (
    MAX_PAGES,
    Bar,
    HttpApi,
    exit_code,
    group_people,
    ingest,
    judge,
    paged,
    refuse,
    report_ingest_failures,
    wait_job,
    write_exif_time,
)
from scripts.bench.library_eval_exclusion import require_main_boxes
from src.domain.memory_scoring import overlap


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


# ------------------------------------------------------------------ the run against the API

JOB_TIMEOUT = lm.JOB_TIMEOUT_SECONDS
ENTRY_SPAN_DAYS = 700  # GET {L}/calendar/events answers at most 800 days a call
LIBRARY_FIRST_DAY = date(2019, 1, 1)
LIBRARY_LAST_DAY = date(2028, 1, 1)


class LifeApi(HttpApi):
    """The product's routes over HTTP, plus the one multipart upload the calendar needs."""

    def post_file(self, path: str, name: str, content: bytes) -> Any:
        return self._send('POST', path, files={'file': (name, content, 'text/calendar')})


@dataclass
class Run:
    """What every row reads: the API, the plan, the photos with their image ids, the calendar entries."""

    api: Any
    work: Path
    root: str
    plain: bool
    plan: dict[str, Any]
    photos: list[dict[str, Any]]
    windows: dict[int, tuple[datetime, datetime]]
    persons: set[str] = field(default_factory=set)
    entries: dict[int, dict[str, Any]] = field(default_factory=dict)
    meanings_on: bool = False
    hours: tuple[int, int] = (ALBUM_LEAD_HOURS, ALBUM_TAIL_HOURS)

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {p['image_id']: p for p in self.photos if p.get('image_id')}

    def with_group(self, *groups: str) -> list[dict[str, Any]]:
        return [p for p in self.photos if p['group'] in groups]

    def save(self) -> None:
        (self.work / LIFE_MANIFEST).write_text(
            json.dumps({'plan': self.plan, 'photos': self.photos})
        )


def _is_unrouted(response: httpx.Response) -> bool:
    try:
        return bool(response.json().get('detail') == 'Not Found')
    except ValueError:
        return False


def routed(label: str, call: Callable[[], Any], also: tuple[int, ...] = ()) -> Any:
    """Run an API call; a route this build does not serve is a missing precondition (exit 8) that names it.

    FastAPI answers an unknown route 404 ``{"detail": "Not Found"}`` or 405; a status in ``also`` is a refused
    query value (a filter the build does not know yet). The product's own 404 carries a coded body and passes.
    """
    try:
        return call()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        unknown = status == httpx.codes.METHOD_NOT_ALLOWED or (
            status == httpx.codes.NOT_FOUND and _is_unrouted(exc.response)
        )
        if unknown or status in also:
            refuse(
                f'{label} is not served by this build (HTTP {status}): this row needs a later stage'
            )
        raise


def ingest_first(run: Run) -> None:
    first = [p for p in run.photos if p['group'] != 'late']
    failed = ingest(run.api, first, run.root, lm.SOURCE)
    run.save()
    if failed:
        raise SystemExit(report_ingest_failures(failed, len(first)))


def prepare_run(api: Any, work: Path, root: str, plain: bool) -> Run:
    """Ingest the first part of the library, group people, exclude, set the profile, build, add the calendar."""
    manifest = json.loads((work / MANIFEST).read_text())
    require_main_boxes(manifest['photos'])
    life = json.loads((work / LIFE_MANIFEST).read_text())
    run = Run(
        api,
        work,
        root,
        plain,
        life['plan'],
        life['photos'],
        data.windows_of((work / 'calendar.ics').read_text()),
        hours=(0, 0) if plain else (ALBUM_LEAD_HOURS, ALBUM_TAIL_HOURS),
    )
    ingest_first(run)
    group_people(api, JOB_TIMEOUT)
    base = run.with_group('base', 'late')
    run.persons, _, not_grouped = lm.exclude(api, run.with_group('base'), JOB_TIMEOUT)
    for p in base:
        p['excluded'] = p['excluded'] and p['identity'] not in not_grouped
    run.meanings_on = api.get('/library/meanings/status')['state'] == 'on'
    numbers, _ = lm.profile_numbers(base, run.meanings_on)
    lm.set_memories_profile(api, numbers)
    wait_job(api, api.post('/library/events/rebuild', {'scope': 'full'})['id'], JOB_TIMEOUT)
    connect_calendar(run)
    wait_job(api, api.post('/library/memories/build', {})['id'], JOB_TIMEOUT)
    return run


def connect_calendar(run: Run) -> None:
    """Add ``calendar.ics`` as a file account (matching runs as its entries are written) and read its entries."""
    api = run.api
    existing = [
        a for a in api.get('/library/calendar/accounts')['accounts'] if a['provider'] == 'ics_file'
    ]
    if not existing:
        text = (run.work / 'calendar.ics').read_bytes()
        account = routed(
            'POST calendar/accounts/ics',
            lambda: api.post_file('/library/calendar/accounts/ics', 'calendar.ics', text),
        )
        for source in api.get(f'/library/calendar/accounts/{account["account_id"]}/sources')[
            'sources'
        ]:
            if not source['enabled']:
                api.patch(
                    f'/library/calendar/accounts/{account["account_id"]}/sources',
                    {'sources': [{'source_id': source['source_id'], 'enabled': True}]},
                )
    run.entries = series_entries(api)


def series_entries(api: Any) -> dict[int, dict[str, Any]]:
    """The calendar entries of the series, by series index (an entry starts on the series' first day)."""
    out: dict[int, dict[str, Any]] = {}
    day = LIBRARY_FIRST_DAY
    while day < LIBRARY_LAST_DAY:
        end = day + timedelta(days=ENTRY_SPAN_DAYS - 1)
        window: dict[str, Any] = {'from': day.isoformat(), 'to': end.isoformat()}
        for row in paged(api, '/library/calendar/events', 'events', **window):
            k = data.series_index(date.fromisoformat(row['start'][:10]))
            if k is not None and row['event_type'] == 'default':
                out[k] = row
        day = end + timedelta(days=1)
    return out


def album_photo_ids(api: Any, album_id: str) -> set[str]:
    """Every photo of a smart album, page by page (the album is read through the timeline buckets)."""
    buckets = api.get('/library/timeline/buckets', smart_album=album_id, granularity='month')
    keys = [b['key'] for b in buckets['buckets']] + (
        ['undated'] if buckets['undated_count'] else []
    )
    return {
        p['image_id']
        for key in keys
        for p in paged(api, f'/library/smart_albums/{album_id}/photos', 'photos', bucket=key)
    }


def albums_of(run: Run) -> list[int]:
    """The series whose entry is public and whose photos are in the library at the first import."""
    skip = {*run.plan['private'], *run.plan['all_late']}
    return [k for k in sorted(run.entries) if k not in skip and k in run.windows]


class AlbumCount:
    """Micro counts of one pass over the albums."""

    def __init__(self) -> None:
        self.expected = self.hit = self.foreign = self.present = 0
        self.excluded_n = self.excluded_hits = self.utility_n = self.utility_hits = 0

    def add(self, run: Run, series: int, present: set[str]) -> None:
        by_id = run.by_id()
        exp = data.expected_files(run.photos, series, run.windows[series], run.hours, late=False)
        exp_ids = {p['image_id'] for p in run.photos if p['file'] in exp}
        in_series = [p for p in run.photos if p['series'] == series and p['group'] == 'base']
        self.excluded_n += sum(p['excluded'] for p in in_series)
        self.utility_n += sum(p['kind'] == 'utility' for p in in_series)
        self.expected += len(exp_ids)
        self.present += len(present)
        for image_id in present:
            photo = by_id.get(image_id)
            if photo is not None and photo['excluded']:
                self.excluded_hits += 1
            elif photo is not None and photo['kind'] == 'utility':
                self.utility_hits += run.meanings_on
            elif image_id in exp_ids:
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
        judge(ALBUM_EXCLUDED, count.excluded_hits, count.excluded_n, n),
    ]
    rows.append(
        judge(ALBUM_UTILITY, count.utility_hits, count.utility_n, n)
        if run.meanings_on
        else {'bar': ALBUM_UTILITY.name, 'verdict': 'not_measured', 'reason': 'meanings off'}
    )
    return [{**r, 'window': 'plain' if run.plain else 'default'} for r in rows]


# ------------------------------------------------------------------ row late

SAVED_MEMORIES = 12  # memories a person saves, edits and later refreshes
EVENT_KIND = 'event'


def listing(api: Any, path: str, **params: Any) -> list[dict[str, Any]]:
    """The rows of every page of a cursor list whose row key this script does not need to know."""
    rows: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        extra = {'cursor': cursor} if cursor else {}
        page = api.get(path, limit=100, **params, **extra)
        rows += next((v for v in page.values() if isinstance(v, list)), [])
        cursor = page.get('next_cursor')
        if not cursor:
            return rows
    raise SystemExit(f'{path} has more than {MAX_PAGES} pages')


def series_of_card(card: dict[str, Any]) -> int | None:
    return data.series_index(date.fromisoformat(card['period_start'][:10]))


def eligible_late(run: Run, series: int) -> list[dict[str, Any]]:
    return [
        p for p in run.photos if p['series'] == series and p['group'] == 'late' and data.eligible(p)
    ]


def suggested_series(run: Run) -> set[int]:
    """The held-back series whose entry has a suggested album now (the card is searched for the entry's id)."""
    cards = routed('GET calendar/albums', partial(listing, run.api, '/library/calendar/albums'))
    text = json.dumps(cards)
    return {k for k in run.plan['all_late'] if run.entries[k]['calendar_event_id'] in text}


def memory_ids(detail: dict[str, Any]) -> list[str]:
    return [p['image_id'] for chapter in detail['chapters'] for p in chapter['photos']]


def edit_saved(run: Run, card: dict[str, Any], n: int, series: int) -> dict[str, Any]:
    """Save a memory, rename it, take a photo out and put one of another series in; what must survive a refresh."""
    api, path = run.api, f'/library/memories/{card["memory_id"]}'
    detail = api.get(path)
    title = f'Kept {n}'
    api.patch(path, {'title': title, 'state': 'saved', 'expected_revision': detail['revision']})
    removed = memory_ids(detail)[0]
    api.post(f'{path}/photos/remove', {'image_ids': [removed]})
    added = next(
        p['image_id']
        for p in run.with_group('base')
        if p['series'] != series and data.eligible(p) and p.get('image_id')
    )
    routed('POST memories/photos', partial(api.post, f'{path}/photos', {'image_ids': [added]}))
    return {
        'memory_id': card['memory_id'],
        'series': series,
        'title': title,
        'removed': removed,
        'added': added,
        'count': api.get(path)['photo_count'],
    }


def track_memories(run: Run, ready: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The memories of series that will get late photos: the first few saved and edited, the rest left suggested."""
    saved: list[dict[str, Any]] = []
    suggested: list[dict[str, Any]] = []
    for card in ready:
        k = series_of_card(card)
        if card['kind'] != EVENT_KIND or card['state'] != 'suggested' or k is None:
            continue
        if not eligible_late(run, k):
            continue
        if len(saved) < SAVED_MEMORIES:
            saved.append(edit_saved(run, card, len(saved), k))
        else:
            suggested.append({'series': k, 'count': card['photo_count']})
    return {'saved': saved, 'suggested': suggested}


def late_in_albums(run: Run) -> dict[str, Any]:
    hit = wanted = 0
    for series, album_id in run.plan['albums'].items():
        want = {p['image_id'] for p in eligible_late(run, int(series))}
        hit += len(want & album_photo_ids(run.api, album_id))
        wanted += len(want)
    return judge(LATE_IN_ALBUM, hit, wanted, len(run.plan['albums']))


def saved_kept(run: Run, t: dict[str, Any], cards: dict[str, dict[str, Any]]) -> bool:
    """A saved memory is unchanged by the build, counts the new photos, and after refresh holds them and keeps the edits."""
    api, path = run.api, f'/library/memories/{t["memory_id"]}'
    new = len(eligible_late(run, t['series']))
    card = cards.get(t['memory_id'], {})
    if card.get('photo_count') != t['count'] or card.get('n_new_photos') != new:
        return False
    ref = routed('POST memories/refresh', partial(api.post, f'{path}/refresh', {}))
    if wait_job(api, ref['id'], JOB_TIMEOUT) != 'completed':
        return False
    after = api.get(path)
    ids = memory_ids(after)
    return (
        after['photo_count'] == t['count'] + new
        and after.get('n_new_photos') == 0
        and after['title'] == t['title']
        and t['removed'] not in ids
        and t['added'] in ids
    )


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
    run.save()
    if failed:
        raise SystemExit(report_ingest_failures(failed, len(late)))
    rows.append(late_in_albums(run))
    wait_job(api, api.post('/library/events/rebuild', {'scope': 'full'})['id'], JOB_TIMEOUT)
    ok = (set(run.plan['all_late']) - before) & suggested_series(run)
    rows.append(judge(LATE_SUGGESTION, len(ok), len(run.plan['all_late']), 0))
    wait_job(api, api.post('/library/memories/build', {})['id'], JOB_TIMEOUT)
    cards = {c['memory_id']: c for c in listing(api, '/library/memories')}
    counted = [
        c['photo_count'] - t['count'] == len(eligible_late(run, t['series']))
        for t in tracked['suggested']
        for c in cards.values()
        if c['kind'] == EVENT_KIND
        and c['state'] == 'suggested'
        and series_of_card(c) == t['series']
    ]
    rows.append(judge(LATE_IN_MEMORY, sum(counted), len(tracked['suggested']), 0))
    kept = [saved_kept(run, t, cards) for t in tracked['saved']]
    rows.append(judge(LATE_SAVED, sum(kept), len(tracked['saved']), 0))
    return rows


# ------------------------------------------------------------------ rows named and twins

NAMED_REASON = 'Named in the title'
TWIN_KINDS = ('calendar', 'birthday', 'holiday', 'trip', 'event')


def ensure_late(run: Run) -> None:
    """Rows after ``late`` read the whole library: bring in the held-back photos and build when they are not in."""
    pending = [p for p in run.with_group('late') if not p.get('image_id')]
    if not pending:
        return
    failed = ingest(run.api, pending, run.root, lm.SOURCE)
    run.save()
    if failed:
        raise SystemExit(report_ingest_failures(failed, len(pending)))
    for path, body in (
        ('/library/events/rebuild', {'scope': 'full'}),
        ('/library/memories/build', {}),
    ):
        wait_job(run.api, run.api.post(path, body)['id'], JOB_TIMEOUT)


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
        person, _ = lm.main_face_person(api, [p for p in base if p['identity'] == identity])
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
    wait_job(api, api.post('/library/events/rebuild', {'scope': 'full'})['id'], JOB_TIMEOUT)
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


ROW_FUNCS: dict[str, Callable[[Run], list[dict[str, Any]]]] = {
    'albums': row_albums,
    'late': row_late,
    'named': row_named,
    'twins': row_twins,
}


def print_row(row: dict[str, Any]) -> None:
    """One line per verdict: the bar, the verdict, the count, the rate and its bounds (never an id or a name)."""
    if row['verdict'] == 'not_measured':
        print(f'{row["bar"]}: not measured ({row["reason"]})')
    elif 'k' in row:
        rate = 'n/a' if row['rate'] is None else f'{row["rate"]:.4f}'
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {rate}, '
            f'lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f}, groups {row["identities"]})'
        )
    else:
        print(f'{row["bar"]}: {json.dumps({k: v for k, v in row.items() if k != "bar"})}')


def run_rows(args: argparse.Namespace, api: Any | None = None) -> int:
    client = api or LifeApi(args.api, args.project)
    print(json.dumps(registered()))
    run = prepare_run(client, args.work, args.ingest_root or str(args.work), args.window == 'plain')
    rows: list[dict[str, Any]] = []
    for name in ROWS if args.row == 'all' else (args.row,):
        if name in ROW_FUNCS:
            rows += ROW_FUNCS[name](run)
    for row in rows:
        print_row(row)
    return exit_code(rows)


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
