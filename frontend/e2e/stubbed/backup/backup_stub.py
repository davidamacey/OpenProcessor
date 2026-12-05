"""Stub data for the Backup page, the restore dialogs and the maintenance screen, on the routes of
`src/schemas/curation/backup.py` (`contracts/ts/libraryWire.ts`) with the state they change.

Every body is built from the examples of the generated library wire models through
`fixtures.wire`: an override key a model lacks raises. `serve_backup(stub)` serves the library
shell and the routes and returns the `BackupData` a test reads to know what is on screen and what
was written. A state of a target carries its own served sentence; the page may not hold one.
"""

from __future__ import annotations

import datetime as dt
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The shared library stub sits beside this folder; the audit loads this module by plain name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))
from fixtures.contract import job
from fixtures.wire import (
    backup_run,
    backup_target,
    kept_database,
    maintenance_refusal,
    maintenance_state,
    restore_point,
)
from stub_data import LIBRARY_URL, serve_library


URL = f'{LIBRARY_URL}/backup'
PAGE = 20
TARGET_ID = '7c1e5a40-92d3-4b6f-8a1c-5e0d2f9b3a64'

# The eight states of a target and the sentence the server serves for each (the words of
# `src/domain/backup_words.py`).
STATES = {
    'ok': 'Backed up 9 minutes ago. A restore test last passed 2 days ago.',
    'never_run': 'Nothing has been backed up to this place yet.',
    'overdue': 'The last backup was 3 days ago, and the next one is overdue.',
    'failing': (
        'The last backup did not finish. Your library database could not be copied, so this backup '
        'was not kept. Your library and your earlier backups are untouched. Open the recent backups '
        'to see what went wrong, then back up again.'
    ),
    'target_missing': (
        'This backup place was not found. If it is a disk, check that it is plugged in and mounted. '
        'Nothing was copied, and no new backup place was made on another disk.'
    ),
    'target_full': (
        'This backup place has too little free space for another backup. Free some space or choose '
        'another place. Nothing was copied.'
    ),
    'wrong_password': (
        "This backup place did not accept its password. Check the place's password file on the "
        'server. Nothing was copied.'
    ),
    'not_verified': (
        'Backed up 9 minutes ago, but no copy has been checked by restoring it in the last 14 days.'
    ),
}
# The served colour of each state, as the server's own table gives it.
TONES = {
    'ok': 'ok',
    'never_run': 'neutral',
    'overdue': 'warn',
    'failing': 'bad',
    'target_missing': 'bad',
    'target_full': 'bad',
    'wrong_password': 'bad',
    'not_verified': 'warn',
}
# Why a state's copies cannot be checked or restored; the states that are not listed can.
COPIES_UNAVAILABLE = {
    'never_run': 'Nothing has been backed up here yet, so there is nothing to check or restore.',
    'target_missing': (
        'This backup place was not found, so its copies cannot be checked or restored until it is back.'
    ),
    'wrong_password': (
        'This backup place did not accept its password, so its copies cannot be checked or restored '
        'until the password file is right.'
    ),
}
SEE_RUNS = 'See the recent backups'
OFFLINE_WORDS = {
    'label': 'Putting your library back',
    'message': 'Please wait. This page comes back by itself when the copy is in place.',
}
READ_ONLY_WORDS = {
    'label': 'Getting ready to restore',
    'message': 'Photos can be looked at, but nothing can be changed until the restore is done.',
}


def job_ref(job_id: str, label: str) -> dict[str, Any]:
    return {
        'kind': 'backup_job',
        'kind_label': label,
        'id': job_id,
        'label': label,
        'started_at': None,
    }


def make_target(state: str = 'ok', **over: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        'target_id': TARGET_ID,
        'name': 'local',
        'display_name': 'This server',
        'state': state,
        'state_message': STATES[state],
        'tone': TONES[state],
        'copies_unavailable': COPIES_UNAVAILABLE.get(state),
        'see_runs_label': SEE_RUNS if TONES[state] == 'bad' else None,
        'primary_act': {'not_verified': 'check', 'failing': 'runs'}.get(state, 'run'),
    }
    if state == 'never_run':
        fields.update(last_run=None, last_success_at=None, last_verified_at=None, bytes_total=None)
    elif state == 'not_verified':
        fields.update(last_verified_at=None)
    else:
        # The last check is of an earlier copy than the newest one, as "checked 2 days ago" says.
        fields.update(last_verified_at='2026-11-28T04:00:00Z')
    return backup_target(**{**fields, **over})


NEWEST_POINT = dt.datetime(2026, 11, 30, 3, 9, tzinfo=dt.UTC)


def _moment_words(moment: dt.datetime) -> str:
    return f'{moment:%A} {moment.day} {moment:%B} {moment.year}, {moment:%H:%M}'


def make_points(n: int, *, checked: bool = True) -> list[dict[str, Any]]:
    """`n` restore points, one a day, newest first, each titled by the date of its copy like the
    server's own label; every other one is checked unless `checked` is false (nothing checked)."""
    points = []
    for i in range(n):
        taken = NEWEST_POINT - dt.timedelta(days=i)
        label = _moment_words(taken)
        verified = checked and i % 2 == 0
        points.append(
            restore_point(
                run_id=f'6c0e5a40-92d3-4b6f-8a1c-{i:012d}',
                taken_at=taken.strftime('%Y-%m-%dT%H:%M:%SZ'),
                label=label,
                confirm_phrase='restore',
                summary=f'{52_310 - i * 40:,} photos, 1,204 faces named, 3 trained models.',
                verified=verified,
                verified_at=(taken + dt.timedelta(minutes=32)).strftime('%Y-%m-%dT%H:%M:%SZ')
                if verified
                else None,
            )
        )
    return points


@dataclass
class BackupData:
    """What `serve_backup` serves and what the screens changed."""

    targets: list[dict[str, Any]]
    points: list[dict[str, Any]]
    runs: list[dict[str, Any]]
    kept: dict[str, Any] | None = None
    maintenance: dict[str, Any] = field(default_factory=maintenance_state)
    # Each read of `GET /maintenance` answers the next item; the last one stays.
    maintenance_script: list[dict[str, Any]] = field(default_factory=list)
    job_status: str = 'completed'
    job_error: str | None = None
    overview_reads: int = 0
    writes: list[tuple[str, Any]] = field(default_factory=list)


def serve_backup(
    stub: Any,
    states: tuple[str, ...] = ('ok',),
    n_points: int | None = None,
    n_runs: int | None = None,
    kept: bool = False,
    maintenance: dict[str, Any] | None = None,
) -> BackupData:
    """Serve a library with the backup routes, and every write they take."""
    serve_library(stub, total=240, n_months=6)
    targets = [
        make_target(
            state,
            **(
                {}
                if i == 0
                else {'target_id': f'7c1e5a40-92d3-4b6f-8a1c-{i:012d}', 'name': f'place {i + 1}'}
            ),
        )
        for i, state in enumerate(states)
    ]
    # A place that never ran has no copies and no runs; one never checked has no checked copy.
    first = states[0] if states else 'ok'
    never = first == 'never_run'
    if n_points is None:
        n_points = 0 if never else 3
    if n_runs is None:
        n_runs = 0 if never else 3
    data = BackupData(
        targets,
        make_points(n_points, checked=first != 'not_verified'),
        [
            backup_run(
                run_id=f'5c0e5a40-92d3-4b6f-8a1c-{i:012d}', message=f'Backed up on day {i + 1}.'
            )
            for i in range(n_runs)
        ],
        kept_database() if kept else None,
        maintenance or maintenance_state(),
    )

    def overview(_request: Any, _match: Any) -> Any:
        data.overview_reads += 1
        if data.maintenance['level'] == 'offline':
            return maintenance_refusal(data.maintenance)
        return {
            'targets': data.targets,
            'kept_database': data.kept,
            'maintenance': data.maintenance,
            'add_target_hint': (
                'To add a place to back up to, run this on the server with your own name and place.'
            ),
            'add_target_command': './openprocessor backup target add NAME --repository URL',
            'time_zones': ['UTC', 'Europe/Lisbon', 'Asia/Tokyo'],
        }

    stub.on('GET', r'/backup$', overview)

    def read_maintenance(_request: Any, _match: Any) -> Any:
        if len(data.maintenance_script) > 1:
            data.maintenance = data.maintenance_script.pop(0)
        elif data.maintenance_script:
            data.maintenance = data.maintenance_script[0]
        return data.maintenance

    stub.on('GET', r'/maintenance$', read_maintenance)

    def page_of(
        items: list[dict[str, Any]], request: Any, key: str, model_total: int
    ) -> dict[str, Any]:
        query = parse_qs(urlparse(request.url).query)
        start = int(query.get('cursor', ['0'])[0])
        end = min(len(items), start + PAGE)
        return {
            key: items[start:end],
            'next_cursor': str(end) if end < len(items) else None,
            'total': model_total,
            'total_capped': False,
            'total_unknown': False,
        }

    stub.on(
        'GET',
        r'/backup/targets/([^/]+)/restore_points$',
        lambda r, m: page_of(data.points, r, 'points', len(data.points)),
    )
    stub.on(
        'GET',
        r'/backup/targets/([^/]+)/runs$',
        lambda r, m: page_of(data.runs, r, 'runs', len(data.runs)),
    )

    def patch(request: Any, match: Any) -> Any:
        body = request.post_data_json
        data.writes.append(('patch', (match.group(1), body)))
        target = next(t for t in data.targets if t['target_id'] == match.group(1))
        if 'enabled' in body:
            target['enabled'] = body['enabled']
        for key in ('time_zone', 'schedule_hour', 'every_hours'):
            if key in body:
                target['schedule'][key] = body[key]
        for key in ('keep_daily', 'keep_weekly', 'keep_monthly'):
            if key in body:
                target['retention'][key] = body[key]
        if 'verify_every_days' in body:
            target['verify_every_days'] = body['verify_every_days']
        target['state_message'] = 'Saved. ' + target['state_message']
        return target

    stub.on('PATCH', r'/backup/targets/([^/]+)$', patch)

    def started(kind: str, label: str) -> Any:
        def handler(request: Any, match: Any) -> Any:
            body = request.post_data_json if request.post_data else None
            data.writes.append((kind, (match.group(1), body)))
            return (202, job_ref(f'job-{kind}', label))

        return handler

    stub.on('POST', r'/backup/targets/([^/]+)/run$', started('run', 'Backup'))
    stub.on('POST', r'/backup/targets/([^/]+)/verify$', started('verify', 'Check'))

    def read_job(_request: Any, match: Any) -> Any:
        return job(
            match.group(1),
            data.job_status,
            kind='backup_run',
            scope='deployment',
            project=None,
            queue='backup',
            error_message=data.job_error,
        )

    stub.on('GET', r'/jobs/([a-z0-9-]+)$', read_job)

    def restore(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        data.writes.append(('restore', body))
        point = next((p for p in data.points if p['run_id'] == body['run_id']), None)
        if point is None or body['confirm'] != point['confirm_phrase']:
            return (422, {'detail': 'The text you typed is not the one this copy asks for.'})
        data.kept = kept_database()
        return (202, job_ref('job-restore', 'Restore'))

    stub.on('POST', r'/backup/restore$', restore)

    def swap(kind: str, label: str) -> Any:
        def handler(_request: Any, _match: Any) -> Any:
            data.writes.append((kind, None))
            data.kept = None
            return (202, job_ref(f'job-{kind}', label))

        return handler

    stub.on('POST', r'/backup/restore/undo$', swap('undo', 'Undo the restore'))
    stub.on(
        'POST',
        r'/backup/restore/discard_previous$',
        swap('discard', 'Freeing the previous library'),
    )
    return data


def restore_script() -> list[dict[str, Any]]:
    """The maintenance states a restore passes through, one per read: preparing (reads only),
    the swap (offline, two steps), then open again."""
    return [
        maintenance_state(
            'read_only', step=2, steps_total=11, since='2026-11-30T03:12:00Z', **READ_ONLY_WORDS
        ),
        maintenance_state(
            'offline', step=6, steps_total=11, since='2026-11-30T03:12:00Z', **OFFLINE_WORDS
        ),
        maintenance_state(
            'offline', step=7, steps_total=11, since='2026-11-30T03:12:00Z', **OFFLINE_WORDS
        ),
        maintenance_state(),
    ]
