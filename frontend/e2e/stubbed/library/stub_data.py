"""Stub data for the library screens: a library project, its summary, the timeline's month counts
and each month's photos, shaped like the wire models' examples (`contracts/ts/libraryWire.ts`).

Every library screen lane reuses this file. `serve_library(stub)` registers the reads of the
Photos timeline on a `Stub`; a test passes its own numbers (how many photos, over how many months)
or overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import calendar
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The UX audit loads this module as `library.stub_data`; its siblings are imported by plain name.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.contract import job
from fixtures.wire import library_model as model, project, projects_response
from harness.constants import API_PREFIX
from points_stub import serve_points


LIBRARY_SLUG = 'holiday'
LIBRARY_PREFIX = f'{API_PREFIX}/projects/{LIBRARY_SLUG}'
LIBRARY_URL = f'/p/{LIBRARY_SLUG}/library'

# Real ThumbHash placeholders (base64, as the server sends them): soft two-colour gradients.
THUMBHASHES = (
    'qecFLYaEd4eAh3iHiHd4iIRwRwh3',
    'HLkJFYKEh4dwiHd3h3iHd3RwRwiI',
    'mWgGJYR7eIh/d3iHh4h4h4uPuPd4',
    'bPcJDYB7eHh/d4d3d4eHeHt/t/iI',
    'GjkKLYaEh4eAd3h4d3h4h4SASAiI',
    'JmkKBYSEd4dwh4h3eHh4eIt/t/eI',
)
ASPECTS = (1.5, 1.5, 0.667, 1.333, 1.5, 0.75, 1.778, 1.0, 1.5, 0.667, 1.333)
PLACES = ('Lisbon', 'Porto', 'Sintra', 'Faro', 'Coimbra')


def library_project(**over: Any) -> dict[str, Any]:
    """The served summary of a library project (`kind` is what opens the library screens)."""
    return project(
        API_PREFIX,
        LIBRARY_SLUG,
        display_name='Holiday photos',
        is_default=True,
        kind='library',
        **over,
    )


@dataclass(frozen=True)
class Month:
    key: str
    label: str
    count: int


UNDATED = 'undated'


def months(
    total: int, n_months: int, newest: tuple[int, int] = (2024, 12), undated: int = 0
) -> list[Month]:
    """`n_months` month buckets, newest first, sharing `total` photos unevenly (as a real library
    does: busy summers, quiet winters). `undated` adds the wire's last bucket for photos with no
    capture time; its photos are on top of `total`."""
    weights = [2 + (i * 7) % 5 for i in range(n_months)]
    counts = [total * w // sum(weights) for w in weights]
    counts[0] += total - sum(counts)
    year, month = newest
    out = []
    for count in counts:
        out.append(Month(f'{year:04d}-{month:02d}', f'{calendar.month_name[month]} {year}', count))
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    if undated:
        out.append(Month(UNDATED, 'No date', undated))
    return out


def photo_id(key: str, i: int) -> str:
    return f'p{key.replace("-", "")}-{i:05d}'


def tile(key: str, i: int, label: str) -> dict[str, Any]:
    """One `PhotoTile` of month `key`, deterministic from its position."""
    day = 28 - i % 27
    place = PLACES[i % len(PLACES)]
    image_id = photo_id(key, i)
    dated = key != UNDATED
    return {
        'image_id': image_id,
        'aspect': ASPECTS[i % len(ASPECTS)],
        'thumbhash': THUMBHASHES[(i + len(key)) % len(THUMBHASHES)],
        # the route and the content key the server serves (`image_facts.thumbnail_url`)
        'thumbnail_url': f'{LIBRARY_PREFIX}/images/{image_id}/thumbnail?c=k{image_id}',
        'taken_local': f'{key}-{day:02d}T12:00:00' if dated else None,
        'favourite': i % 9 == 0,
        'pick': 'none',
        'badges': ['location'] if i % 4 == 0 else [],
        'alt': f'Photo of {day} {label} in {place}'
        if dated
        else f'Photo without a date in {place}',
        'stack_size': None,
        # the fields the wire always serves, at the value of an ordinary photo
        'motion_url': None,
        'panorama': None,
        'media_kind': 'photo',
        'analysis_words': None,
        'duration_s': None,
        'duration_words': None,
        'preview_url': None,
        'redact': [],
        'redact_pending': False,
    }


@dataclass
class Library:
    """What `serve_library` serves; tests read it to know the ids and counts on screen."""

    months: list[Month]
    photo_requests: list[dict[str, list[str]]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(m.count for m in self.months)

    def month(self, key: str) -> Month:
        return next(m for m in self.months if m.key == key)


def undated_count(lib: Library) -> int:
    return sum(m.count for m in lib.months if m.key == UNDATED)


def summary(lib: Library) -> dict[str, Any]:
    return {
        'photos_total': lib.total,
        'videos_total': 0,
        'tracks_total': 0,
        'photos_undated': undated_count(lib),
        'coverage': {},
        'favourites': lib.total // 9,
        'albums': 4,
        'places_total': len(PLACES),
        'places_data_set': 'geonames-2026-11-24',
    }


def buckets(lib: Library) -> dict[str, Any]:
    return {
        'granularity': 'month',
        'buckets': [
            {
                'key': m.key,
                'label': m.label,
                'short_label': m.label.split()[0][:3] if m.key != UNDATED else m.label,
                'noun': 'photo',
                'count': m.count,
                'first_taken_local': f'{m.key}-01T08:00:00' if m.key != UNDATED else None,
                'last_taken_local': f'{m.key}-28T20:00:00' if m.key != UNDATED else None,
            }
            for m in lib.months
        ],
        'undated_count': undated_count(lib),
        'total': lib.total,
        'revision': 1,
    }


def photos_page(lib: Library, query: dict[str, list[str]]) -> dict[str, Any]:
    """One page of a month: `limit` photos from the `cursor` offset, as the route pages."""
    key = query['bucket'][0]
    month = lib.month(key)
    start = int(query.get('cursor', ['0'])[0])
    limit = int(query.get('limit', ['500'])[0])
    end = min(month.count, start + limit)
    return {
        'next_cursor': str(end) if end < month.count else None,
        'total': month.count,
        'total_capped': False,
        'total_unknown': False,
        'bucket': key,
        'photos': [tile(key, i, month.label) for i in range(start, end)],
    }


def serve_library(stub: Any, total: int = 1204, n_months: int = 24, undated: int = 0) -> Library:
    """Serve a library project and the Photos timeline's reads; returns what is served.
    `undated` adds the "No date" bucket last, as the wire serves it."""
    lib = Library(months(total, n_months, undated=undated) if total else [])
    stub.on(
        'GET',
        rf'^{API_PREFIX}/projects$',
        projects_response(API_PREFIX, [library_project()], default_slug=LIBRARY_SLUG),
    )
    # The project shell reads the class list on every page, a library's too.
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/library$', summary(lib))
    stub.on('GET', r'/library/timeline/buckets$', buckets(lib))

    def photos(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        lib.photo_requests.append(query)
        return photos_page(lib, query)

    stub.on('GET', r'/library/timeline/photos$', photos)
    # The viewer tells the server which photos were opened; the answer is empty.
    stub.on('POST', r'/library/photos/viewed$', (204, '', 'text/plain'))
    # The Photos screen opens with today's card; a library starts with a quiet day.
    stub.on(
        'GET',
        r'/library/today$',
        model(
            'Today',
            day='2026-06-12',
            memories=[],
            featured=[],
            birthdays=[],
            album_suggestions=[],
            collecting=None,
        ),
    )
    # Library settings read the export template (a library starts with none set), and the Photos
    # empty state reads the phones; a library starts with none paired.
    stub.on('GET', r'/library/exports/template$', model('ExportTemplate', revision=1))
    stub.on('GET', r'/library/phone/devices(\?|$)', model('PhoneDevices', devices=[], total=0))
    # Library settings read the ranking that learns; a library starts with it off.
    serve_ranking(stub, 'off')
    # ... and the places-of-interest data set; a library starts without it.
    serve_points(stub)
    return lib


def selected_photos(lib: Library, selection: dict[str, Any]) -> int:
    """How many photos a `LibrarySelection` names, as the server would count them: the single
    photos plus the chosen months, a photo in a chosen month once."""
    ids = selection.get('image_ids') or []
    if ids and not selection.get('buckets'):
        return len(ids)
    keys = selection.get('buckets') or [m.key for m in lib.months]
    alone = [i for i in ids if not any(i.startswith(f'p{k.replace("-", "")}-') for k in keys)]
    return len(alone) + sum(lib.month(k).count for k in keys)


def serve_writes(stub: Any, lib: Library) -> None:
    """Answer the selection writes (annotations, trash) and the undo of an operation."""
    ops = iter(range(1, 10_000))

    def write(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        n = selected_photos(lib, body['selection'])
        return {
            'dry_run': body.get('dry_run', False),
            'n_photos': n,
            'changes': {},
            'op_id': f'op-{next(ops)}',
            'job_id': None,
        }

    stub.on('POST', r'/library/photos/(annotations|trash)$', write)
    stub.on(
        'POST',
        r'/library/operations/[^/]+/undo$',
        {'dry_run': False, 'n_media': 0, 'samples': [], 'op_id': None, 'job_id': None},
    )


def camera_row(i: int = 0, **over: Any) -> dict[str, Any]:
    """One `CameraRow`; `i = 0` is the wire example, the others are other cameras."""
    makes = (('Fujifilm', 'X-T3'), ('Apple', 'iPhone 14 Pro'), ('Canon', 'Canon EOS R5'))
    make, model = makes[i % len(makes)]
    row = {
        'make': make,
        'model': model,
        'serial_suffix': f'{4821 + i}' if i % 3 != 1 else None,
        'photos': 1200 // (i + 1),
        'videos': 14 + i,
        'time_sources': {'exif_original': 1190 // (i + 1), 'gps_utc': 10},
        'offsets': {'+01:00': 1100 // (i + 1), 'none': 100},
        'first_taken': '2016-05-01T09:00:00',
        'last_taken': '2019-08-31T21:10:00',
    }
    return {**row, **over}


def metadata_report(cameras: int = 3, **over: Any) -> dict[str, Any]:
    """A `MetadataReport` (the wire example, with more cameras when asked)."""
    report = {
        'cameras': [camera_row(i) for i in range(cameras)],
        'undated': 12,
        'unreadable': 1,
        'with_location': 800,
        'tracks': 4,
        'parser': 'capture@2',
        'time_source_labels': {'exif_original': 'Camera clock', 'gps_utc': 'GPS time'},
        'offset_labels': {'none': 'Not recorded'},
        'computed_at': '2026-11-20T10:00:00Z',
        'refreshing': False,
    }
    return {**report, **over}


def serve_report(stub: Any, report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Serve a library project and its metadata report; returns the served report."""
    served = report if report is not None else metadata_report()
    serve_library(stub)
    stub.on('GET', r'/library/metadata/report$', served)
    # the camera clocks panel of the same page: one body whose clock is right
    stub.on(
        'GET',
        r'/library/cameras$',
        {
            'cameras': [
                {
                    'camera_id': '0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa',
                    'name': 'Canon EOS R5 (serial ending 4821)',
                    'serial_suffix': '4821',
                    'segments': [],
                    'revision': 0,
                }
            ],
            'next_cursor': None,
        },
    )
    # Exporting the sidecars queues one job that has finished by the time it is read.
    stub.on(
        'POST',
        r'/library/sidecars/export$',
        (
            202,
            {
                'kind': 'library_sidecar_export',
                'kind_label': 'Sidecar export',
                'id': 'job-sidecars',
                'label': 'Sidecar export',
                'started_at': None,
            },
        ),
    )
    stub.on(
        'GET',
        r'/jobs/job-sidecars$',
        job('job-sidecars', 'completed', kind='library_sidecar_export'),
    )
    return served


RANKING_REASONS = {
    'not_enough': 'Not enough saved or dismissed memories yet to learn from.',
    'no_gain': 'Your choices would not order memories better than the default.',
    'offered': None,
    'on': None,
    'off': None,
}
RANKING_WORDS = {
    'not_enough': 'Not enough yet',
    'no_gain': 'No gain',
    'offered': 'Ready',
    'on': 'On',
    'off': 'Off',
}


def ranking_status(state: str) -> dict[str, Any]:
    """A `RankingStatus` in one state, built on the contract's example."""
    return model(
        'RankingStatus',
        state=state,
        state_label=RANKING_WORDS[state],
        reason=RANKING_REASONS[state],
        n_decisions=64,
        n_saved=40,
        n_dismissed=24,
        fitted_weights=None if state != 'on' else {'size': 1.1, 'people': 1.4, 'novelty': 0.5},
    )


def serve_ranking(stub: Any, state: str = 'offered') -> dict[str, Any]:
    """Serve the ranking that learns: read it, turn it on (only when offered) and reset it.
    Returns the live status, so a test sees what the screen changed."""
    live = ranking_status(state)

    def read(_request: Any, _match: Any) -> Any:
        return live

    def patch(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        if body['state'] == 'on' and live['state'] != 'offered':
            return (409, {'detail': 'It can only be turned on when it is offered.'})
        live.update(ranking_status(body['state']))
        return live

    stub.on('GET', r'/library/memories_ranking$', read)
    stub.on('PATCH', r'/library/memories_ranking$', patch)
    return live
