"""What every row of the chapter 8 evaluation shares (lane EK8): the API client, the run's state, the setup.

``prepare_run`` ingests the first part of the library, groups people, excludes, sets the memories profile, builds,
adds ``calendar.ics`` and reads its entries. A route a build does not serve is a missing precondition: ``routed``
names it and exits 8.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import (
    _eval_life_data as data,
    exclusion_truth as et,
    identity_references as refs,
    library_eval_memories as lm,
    memories_placed_truth as pt,
)
from scripts.bench._eval_api import (
    MAX_PAGES,
    HttpApi,
    group_people,
    ingest,
    paged,
    refuse,
    report_ingest_failures,
    run_job,
)
from scripts.bench.library_eval_exclusion import require_main_boxes


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

MANIFEST = 'manifest.json'
LIFE_MANIFEST = 'life_manifest.json'
JOB_TIMEOUT = lm.JOB_TIMEOUT_SECONDS
ENTRY_SPAN_DAYS = 700  # GET {L}/calendar/events answers at most 800 days a call
LIBRARY_FIRST_DAY = date(2019, 1, 1)
LIBRARY_LAST_DAY = date(2028, 1, 1)
REDISCOVER_MIN_AGE_YEARS = 2
VIEW_BATCH = 200  # the beacon takes at most 200 ids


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
    hours: tuple[int, int]
    plan: dict[str, Any]
    photos: list[dict[str, Any]]
    windows: dict[int, tuple[datetime, datetime]]
    persons: set[str] = field(default_factory=set)
    entries: dict[int, dict[str, Any]] = field(default_factory=dict)
    meanings_on: bool = False
    truth: pt.Truth | None = (
        None  # the validated placed truth (``--placed-truth``); None judges nothing
    )
    suspects: list[pt.Suspect] = field(
        default_factory=list
    )  # every placed suspect of the rows run so far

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


def today() -> datetime:
    return datetime.now(UTC)


def set_memories_enabled(api: Any, on: bool) -> None:
    """``PATCH {L}/settings`` ``memories_enabled`` (``LibrarySettingsPatch``): off, the nightly tick starts no
    build and ``POST {L}/memories/build`` answers 409 ``memories_disabled`` (``memories/job.py``)."""
    api.patch(
        '/library/settings',
        {'memories_enabled': on, 'expected_revision': api.get('/library/settings')['revision']},
    )


def record_views(run: Run) -> None:
    """Post the views of a random half of the first part's photos at least two years old, and keep their ids.

    The product keeps a week's rediscover memory stable, so a view that comes after the build that picked a photo
    does not remove it (``builder.pool_keys_of``): the views are in before any memories build."""
    by_id = {p['image_id']: p for p in first_part(run) if p.get('image_id')}
    cutoff = today() - timedelta(days=365 * REDISCOVER_MIN_AGE_YEARS)
    old = sorted(i for i, p in by_id.items() if data.parse_taken(p['taken']) < cutoff)
    viewed = sorted(random.Random(run.plan['seed'] + 9).sample(old, len(old) // 2))
    for start in range(0, len(viewed), VIEW_BATCH):
        body = {'image_ids': viewed[start : start + VIEW_BATCH]}
        routed('POST photos/viewed', partial(run.api.post, '/library/photos/viewed', body))
    run.plan['viewed'] = viewed
    run.save()


def first_part(run: Run) -> list[dict[str, Any]]:
    """The photos of the first import: everything but the held-back ones."""
    return [p for p in run.photos if p['group'] != 'late']


def ingest_first(run: Run) -> None:
    first = first_part(run)
    failed = ingest(run.api, first, run.root, lm.SOURCE)
    run.save()
    if failed:
        raise SystemExit(report_ingest_failures(failed, len(first)))


def prepare_run(
    api: Any,
    work: Path,
    root: str,
    hours: tuple[int, int],
    identity_truth: dict[str, et.Truth],
) -> Run:
    """Ingest the first part of the library with memories off, post the views, group people, exclude, set the
    profile, add the calendar, switch memories on and build.

    ``identity_truth`` (``--truth-jsonl``, by file name) decides which persons the rules exclude: the exclusion
    maps an identity to its persons by the truth's own face box.

    The manifest must carry the stamp of the curated references (``identity_references.require_stamp``): the main
    box of each photo is its identity's verified face (``name_people`` maps an identity to its person by it), and
    an identity with no verified reference is not excluded (its row is not scored)."""
    manifest = json.loads((work / MANIFEST).read_text())
    require_main_boxes(manifest['photos'])
    try:
        refused = refs.require_stamp(manifest)
    except refs.ReferencesError as bad:
        refuse(str(bad))
    life = json.loads((work / LIFE_MANIFEST).read_text())
    life['photos'] = refs.without_refused(life['photos'], refused)
    run = Run(
        api,
        work,
        root,
        hours,
        life['plan'],
        life['photos'],
        data.windows_of((work / 'calendar.ics').read_text()),
    )
    set_memories_enabled(api, False)
    ingest_first(run)
    record_views(run)
    group_people(api, JOB_TIMEOUT)
    base = run.with_group('base', 'late')
    run.persons, _, not_grouped = lm.exclude(
        api, run.with_group('base'), JOB_TIMEOUT, identity_truth
    )
    for p in base:
        p['excluded'] = p['excluded'] and p['identity'] not in not_grouped
    run.meanings_on = api.get('/library/meanings/status')['state'] == 'on'
    numbers, _ = lm.profile_numbers(base, run.meanings_on)
    lm.set_memories_profile(api, numbers)
    run_job(api, '/library/events/rebuild', {'scope': 'full'}, JOB_TIMEOUT)
    connect_calendar(run)
    set_memories_enabled(api, True)
    run_job(api, '/library/memories/build', {}, JOB_TIMEOUT)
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


def memory_ids(detail: dict[str, Any]) -> list[str]:
    return [p['image_id'] for chapter in detail['chapters'] for p in chapter['photos']]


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
        run_job(run.api, path, body, JOB_TIMEOUT)
