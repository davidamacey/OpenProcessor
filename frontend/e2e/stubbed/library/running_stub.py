"""Stub data for the running-it screens: the health report, the queues and stages, the failed jobs,
the statistics snapshot and what leaves this host, on the routes of `contracts/ts/libraryWire.ts`
(`src/schemas/curation/library_running.py`) with the state they change.

Bodies are built from the examples of the generated library wire models through
`fixtures.wire.library_model`: an override key a model lacks raises. `serve_running(stub)` serves
the library shell (`stub_data.serve_library`) and the routes, and returns the `RunningData` a
test reads to know what is on screen and what was written. A test overrides a route with a later
`stub.on(...)`.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The shared library stub sits beside this file; the audit loads this module as `library.running_stub`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model as model
from stub_data import LIBRARY_URL, serve_library


KINDS = (
    ('missing_original', 'The original of {n} is not on your folder any more.'),
    ('unknown_file', '{n} is in your folder but not in your library.'),
    ('checksum_mismatch', 'The file {n} changed since it was added.'),
    ('orphan_derived', 'A generated file of {n} has no photo.'),
)
KIND_LABELS = {
    'missing_original': 'Originals that are missing',
    'unknown_file': 'Files that are not in your library',
    'checksum_mismatch': 'Originals that changed',
    'orphan_derived': 'Leftover generated files',
}
PAGE = 50
COUNT_LABELS = {
    'queued': 'Waiting',
    'running': 'Running',
    'paused': 'Paused',
    'failed': 'Failed',
}
STATE_LABELS = {'off': 'Off', 'on': 'On', 'not_configured': 'Not set up'}
SCOPE_LABELS = {'library': 'This library', 'deployment': 'The whole server'}


def job_view(job_id: str, status: str, error: str | None) -> dict[str, Any]:
    """``JobView`` of a job a screen started and follows."""
    return {
        'id': job_id,
        'kind': 'library_job',
        'status': status,
        'project': 'holiday',
        'scope': 'project',
        'queue': 'library',
        'progress': {'done': 40, 'total': 120} if status == 'running' else {},
        'progress_updated_at': None,
        'result': None,
        'error_code': 'job_failed' if error else None,
        'error_message': error,
        'pause_reason': None,
        'pause_requested': False,
        'cancel_requested': False,
        'attempt': 1,
        'max_attempts': 3,
        'retry_count': 0,
        'requested_by': 'e2e',
        'created_at': '2026-11-27T02:00:00Z',
        'queued_at': None,
        'started_at': '2026-11-27T02:00:05Z',
        'finished_at': None,
        'updated_at': '2026-11-27T02:00:05Z',
    }


def job_ref(job_id: str, label: str) -> dict[str, Any]:
    return {
        'kind': 'library_job',
        'kind_label': label,
        'id': job_id,
        'label': label,
        'started_at': None,
    }


@dataclass
class RunningData:
    """What `serve_running` serves and what the screens changed."""

    findings: list[dict[str, Any]]
    queues: list[dict[str, Any]]
    stages: list[dict[str, Any]]
    failed: list[dict[str, Any]]
    stats: dict[str, Any]
    outbound: list[dict[str, Any]]
    stopped_at_limit: bool = False
    #: What every job started here reads as, and its message when it failed.
    job_status: str = 'completed'
    job_error: str | None = None
    writes: list[tuple[str, Any]] = field(default_factory=list)


def make_findings(n: int) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        kind, sentence = KINDS[i % len(KINDS)]
        name = f'IMG_{i:04d}.JPG'
        out.append(
            {
                'finding_id': f'4a6c8e02-1b3d-4f57-9a8c-{i:012d}',
                'kind': kind,
                'kind_label': KIND_LABELS[kind],
                'state': 'open',
                'sentence': sentence.format(n=name),
                'image_id': None,
                'path': f'Trips/2019/Lisbon/{name}',
                'found_at': '2026-11-27T02:10:00Z',
                'closed_at': None,
            }
        )
    if n > 2:
        out[-1].update(state='resolved', closed_at='2026-11-28T02:10:00Z')
        out[-2].update(state='dismissed', closed_at='2026-11-28T01:10:00Z')
    return out


GPU_HOLD = {
    'since': '2026-12-06T15:04:05+00:00',
    'reason': 'Paused while training uses the GPU.',
}


def make_queues(paused: bool = False, gpu_hold: bool = False) -> list[dict[str, Any]]:
    return [
        model(
            'QueueState',
            queue='library',
            label='Library work',
            paused=False,
            counts={'queued': 3, 'running': 1, 'paused': 0, 'failed': 2},
            gpu_hold=GPU_HOLD if gpu_hold else None,
        ),
        model(
            'QueueState',
            queue='places',
            label='Places and meanings',
            paused=paused,
            counts={'queued': 0, 'running': 0, 'paused': 0, 'failed': 0},
        ),
    ]


def make_stages() -> list[dict[str, Any]]:
    """The stages as the server serves them: every one runs for the photos that miss it
    (`src/domain/queue_words.py` STAGES)."""
    return [
        model('QueueStage', stage='places', label='Places', n_missing=120),
        model(
            'QueueStage',
            stage='meanings',
            label='Meanings',
            job_kind='library_meanings_build',
            n_missing=0,
        ),
    ]


def make_failed(n: int) -> list[dict[str, Any]]:
    return [
        {
            'id': f'fail-{i}',
            'kind': 'library_places',
            'status': 'failed',
            'project': 'holiday',
            'scope': 'project',
            'queue': 'library',
            'progress': {},
            'progress_updated_at': None,
            'result': None,
            'error_code': 'reader_stopped',
            'error_message': f'The places reader stopped after {i + 1} {"photo" if i == 0 else "photos"}. Try again.',
            'pause_reason': None,
            'pause_requested': False,
            'cancel_requested': False,
            'attempt': 1,
            'max_attempts': 3,
            'retry_count': 0,
            'requested_by': 'e2e',
            'created_at': '2026-11-27T02:00:00Z',
            'queued_at': None,
            'started_at': '2026-11-27T02:00:05Z',
            'finished_at': '2026-11-27T02:10:00Z',
            'updated_at': '2026-11-27T02:10:00Z',
        }
        for i in range(n)
    ]


LIBRARY_TOTAL = 240


def make_stats(computed: bool = True) -> dict[str, Any]:
    if not computed:
        return model(
            'LibraryStatistics',
            computed_at=None,
            n_photos=0,
            n_videos=0,
            n_live_photos=0,
            n_raw_pairs=0,
            bytes_uploaded=0,
            bytes_on_folders=0,
            bytes_videos=0,
            photos_by_year={},
            days=[],
            sentence='The statistics have not been computed yet.',
        )
    end = date(2026, 11, 27)
    days = [
        {'day': (end - timedelta(days=i)).isoformat(), 'photos': (i * 7 % 23) + (i % 3) * 5}
        for i in range(365)
        if i % 4 != 3
    ]
    return model(
        'LibraryStatistics',
        computed_at='2026-11-28T03:00:00Z',
        days=days,
        # The server reads the photo count and the years from the same tallies as the sidebar.
        n_photos=LIBRARY_TOTAL,
        photos_by_year={'2024': 96, '2025': 112, '2026': LIBRARY_TOTAL - 96 - 112},
        sentence='Computed last night. Photos added today are not counted yet.',
    )


# What the server serves for a few of its places (`src/domain/outbound.py`): a name, what is sent
# and where it is changed.
OUTBOUND_PLACES = (
    (
        'Picture labeling model',
        'Crops of your photos, to the labeling model you set.',
        'Settings, Models: pick a model that runs on this host, or switch the model off.',
    ),
    (
        'Memory titles from a hosted model',
        'A few facts about a memory, as text only, to the model you set. No picture and no name.',
        'Settings, Memories: set titles to "off".',
    ),
    (
        'Google Calendar',
        'A sign-in and a request for the entries of the calendars you switched on.',
        'Settings, Calendar: disconnect the account.',
    ),
    (
        'Search words translated by a hosted model',
        'The words a search leaves after its chips, as text only, to the model you set.',
        'Settings, Search: set translation to "local" or "off".',
    ),
    (
        'Typed questions put to a hosted model',
        'A typed question, as text only with names and places replaced. No picture.',
        'Settings, Search: set questions to "local" or "off".',
    ),
)


def make_outbound(n: int = 5) -> list[dict[str, Any]]:
    states = ('off', 'on', 'not_configured')
    return [
        model(
            'OutboundEntry',
            entry_id=f'entry_{i}',
            label=OUTBOUND_PLACES[i % len(OUTBOUND_PLACES)][0],
            sends=OUTBOUND_PLACES[i % len(OUTBOUND_PLACES)][1],
            state=states[i % 3],
            state_label=STATE_LABELS[states[i % 3]],
            scope='library' if i % 2 else 'deployment',
            scope_label=SCOPE_LABELS['library' if i % 2 else 'deployment'],
            where_to_change=OUTBOUND_PLACES[i % len(OUTBOUND_PLACES)][2],
        )
        for i in range(n)
    ]


def outbound_sentence(entries: list[dict[str, Any]]) -> str:
    """The server's own line: how many places send data away now (`SOME_SENT`) or none (`NOTHING_SENT`)."""
    n_on = sum(1 for e in entries if e['state'] == 'on')
    return (
        f'{n_on} of these send data away from this host now.'
        if n_on
        else 'Nothing is sent away from this host.'
    )


def serve_running(
    stub: Any,
    n_findings: int = 5,
    n_failed: int = 2,
    stats: bool = True,
    n_outbound: int = 5,
    paused: bool = False,
    gpu_hold: bool = False,
) -> RunningData:
    """Serve a library with the running-it routes, and every write they take."""
    serve_library(stub, total=LIBRARY_TOTAL, n_months=6)
    data = RunningData(
        make_findings(n_findings),
        make_queues(paused, gpu_hold),
        make_stages(),
        make_failed(n_failed),
        make_stats(stats),
        make_outbound(n_outbound),
    )

    def health_page(request: Any, _match: Any) -> Any:
        q = parse_qs(urlparse(request.url).query)
        closed = q.get('closed', ['false'])[0] == 'true'
        shown = (
            list(data.findings) if closed else [f for f in data.findings if f['state'] == 'open']
        )
        start = int(q.get('cursor', ['0'])[0])
        end = min(len(shown), start + PAGE)
        open_n = sum(1 for f in data.findings if f['state'] == 'open')
        return model(
            'HealthReport',
            findings=shown[start:end],
            next_cursor=str(end) if end < len(shown) else None,
            total=len(shown),
            stopped_at_limit=data.stopped_at_limit,
            sentence=f'{open_n} problems need a look.' if open_n else 'Nothing needs a look.',
        )

    stub.on('GET', r'/library/health_report(\?|$)', health_page)

    def run_health(_request: Any, _match: Any) -> Any:
        data.writes.append(('health_run', None))
        return (202, job_ref('job-health', 'Health check'))

    stub.on('POST', r'/library/health_report/run$', run_health)

    def dismiss(request: Any, match: Any) -> Any:
        body = request.post_data_json
        for f in data.findings:
            if f['finding_id'] == match.group(1):
                f['state'] = 'dismissed' if body['dismissed'] else 'open'
        data.writes.append(('dismiss', (match.group(1), body['dismissed'])))
        return health_page(request, match)

    stub.on('POST', r'/library/health_report/([^/]+)/dismiss$', dismiss)

    def queues_body() -> dict[str, Any]:
        return model(
            'Queues',
            queues=data.queues,
            stages=data.stages,
            count_labels=COUNT_LABELS,
            sentence='A pause holds the queue for every library on this server. Jobs that '
            'cannot pause finish what they started.',
        )

    stub.on('GET', r'/library/queues$', lambda r, m: queues_body())

    def set_paused(request: Any, match: Any) -> Any:
        want = match.group(2) == 'pause'
        for q in data.queues:
            if q['queue'] == match.group(1):
                q['paused'] = want
        data.writes.append((match.group(2), match.group(1)))
        return queues_body()

    stub.on('POST', r'/library/queues/([a-z_]+)/(pause|resume)$', set_paused)

    def clear_failed(request: Any, match: Any) -> Any:
        body = request.post_data_json
        data.writes.append(('clear_failed', (match.group(1), body['confirm_count'])))
        data.failed.clear()
        for q in data.queues:
            if q['queue'] == match.group(1):
                q['counts']['failed'] = 0
        return queues_body()

    stub.on('POST', r'/library/queues/([a-z_]+)/clear_failed$', clear_failed)

    def failed_jobs(request: Any, _match: Any) -> Any:
        q = parse_qs(urlparse(request.url).query)
        start = int(q.get('cursor', ['0'])[0])
        end = min(len(data.failed), start + PAGE)
        return {
            'items': data.failed[start:end],
            'next_cursor': str(end) if end < len(data.failed) else None,
        }

    stub.on('GET', r'/jobs$', failed_jobs)
    stub.on(
        'GET',
        r'/jobs/(job-[a-z]+)$',
        lambda r, m: job_view(m.group(1), data.job_status, data.job_error),
    )

    def retry(_request: Any, match: Any) -> Any:
        data.writes.append(('retry', match.group(1)))
        data.failed[:] = [j for j in data.failed if j['id'] != match.group(1)]
        return (202, job_ref('job-retry', 'Places'))

    stub.on('POST', r'/jobs/([a-z0-9-]+)/retry$', retry)

    def run_stage(request: Any, match: Any) -> Any:
        data.writes.append(('stage', (match.group(1), request.post_data_json)))
        return (202, job_ref('job-stage', match.group(1).title()))

    stub.on('POST', r'/library/stages/([a-z_]+)/run$', run_stage)

    stub.on('GET', r'/library/statistics$', lambda r, m: data.stats)

    def refresh(_request: Any, _match: Any) -> Any:
        data.writes.append(('stats_refresh', None))
        return (202, job_ref('job-stats', 'Statistics'))

    stub.on('POST', r'/library/statistics/refresh$', refresh)

    stub.on(
        'GET',
        r'/library/outbound$',
        lambda r, m: model(
            'Outbound',
            entries=data.outbound,
            sentence=outbound_sentence(data.outbound),
        ),
    )
    return data


def hold_reads(
    stub: Any,
    reads: str,
    fail: bool = False,
    detail: str = 'This list could not be read. Try again.',
) -> None:
    """Make the reads whose URL matches `reads` wait forever (the loading state) or answer 500
    with a served sentence, `detail` (the failed state); every other request goes on to the stub."""
    pattern = re.compile(reads)

    def handle(route: Any) -> None:
        if not pattern.search(route.request.url) or route.request.method != 'GET':
            route.fallback()
        elif fail:
            route.fulfill(
                status=500,
                content_type='application/json',
                body=json.dumps({'detail': detail}),
            )

    stub.page.route(f'**{stub.api_prefix}/**', handle)


__all__ = [
    'COUNT_LABELS',
    'LIBRARY_URL',
    'STATE_LABELS',
    'RunningData',
    'hold_reads',
    'serve_running',
]
