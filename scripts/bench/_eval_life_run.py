"""What every row of the chapter 8 evaluation shares (lane EK8): the API client, the run's state, the setup.

``prepare_run`` ingests the first part of the library, groups people, excludes, sets the memories profile, builds,
adds ``calendar.ics`` and reads its entries. A route a build does not serve is a missing precondition: ``routed``
names it and exits 8.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import (
    _eval_life_data as data,
    exclusion_truth as et,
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
    wait_job,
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


def ingest_first(run: Run) -> None:
    first = [p for p in run.photos if p['group'] != 'late']
    failed = ingest(run.api, first, run.root, lm.SOURCE)
    run.save()
    if failed:
        raise SystemExit(report_ingest_failures(failed, len(first)))


def prepare_run(
    api: Any, work: Path, root: str, hours: tuple[int, int], identity_truth: dict[str, et.Truth]
) -> Run:
    """Ingest the first part of the library, group people, exclude, set the profile, build, add the calendar.

    ``identity_truth`` (``--truth-jsonl``, by file name) decides which persons the rules exclude."""
    manifest = json.loads((work / MANIFEST).read_text())
    require_main_boxes(manifest['photos'])
    life = json.loads((work / LIFE_MANIFEST).read_text())
    run = Run(
        api,
        work,
        root,
        hours,
        life['plan'],
        life['photos'],
        data.windows_of((work / 'calendar.ics').read_text()),
    )
    ingest_first(run)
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
        wait_job(run.api, run.api.post(path, body)['id'], JOB_TIMEOUT)
