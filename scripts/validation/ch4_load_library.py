#!/usr/bin/env python3
"""Load a library (or any project) from a folder of photos, through the API, and print the outcome.

Chapter 4 gate tool (phase 4.0 and rows 4, 12, 13): the public sets are loaded the way a person loads
them, with the product's own routes, and the answer is JSON the gate keeps as evidence. Nothing here
reads the database; it calls the routes `contracts/openapi/curation.json` lists.

    ch4_load_library.py [--api URL] create --kind library|workspace SLUG [--display-name TEXT]
    ch4_load_library.py [--api URL] run --project SLUG --folder PATH [--create KIND] [--name NAME]
                        [--extensions jpg,heic,...] [--timeout SECONDS]
    ch4_load_library.py [--api URL] send --project SLUG --target SLUG --count N [--dry-run]

`create` makes a project of the kind (POST /curation/projects, with a fresh idempotency key; a project
that already exists is printed, not created again) and prints its row. `run` adds a folder source to the project (`--create KIND` makes the project
first if it is missing, and waits up to 300 s for it to be `active`), starts it, waits for its run,
then prints counts and every failure as JSON: `{"status", "progress", "failures", "failures_total",
"elapsed_s", "timed_out", "metadata_scan"}`. A library's run starts job `library_metadata_scan` (the videos, GPX tracks and
members of its folders) when it ends; `run` waits for that job too and reports it as
`"metadata_scan": {"job_id", "status", "result", "timed_out"}` with the library's `"library":
{"videos_total", "tracks_total"}` (`"metadata_scan": null` when no scan was started). A library with
faces and no full grouping run also gets job `library_people_group` when the run ends; for a library
`run` waits for that job too and reports it as `"people": {"job_id", "status", "result",
"timed_out"}` (`null` when none started) with `"people_status"`, the served
`GET .../library/people/grouping/status` (faces, faces no person holds, last run). `send` picks
the first N photos of the library's timeline and sends them to an existing project
(`POST .../library/send_to_project`, gate row 13), or only counts them with `--dry-run`.

`--folder` is a path the API process can read: under the source root it mounts (`OP_SOURCE_ROOT_HOST`
in the compose project), written as the container sees it. `--api` defaults to `$OP_API`, else
`http://127.0.0.1:4603`; behind a Cropwright login set `OP_CROPWRIGHT_LIVE_USER` and
`OP_CROPWRIGHT_LIVE_PASSWORD_FILE`.

Waiting: the project's event stream wakes the loop (a frame arrives when something changes); the run
itself is the truth and is read again each time. The whole wait is bounded by `--timeout` (default
3600 s, for the run and again for the metadata scan and for the people grouping); one that has not ended by then is reported with
`timed_out: true` and exit code 3.

Exit codes: 0 loaded with no failure, 1 the run, the metadata scan or the people grouping ended with failures or not
`completed`, 2 a usage or API error, 3 timed out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Final


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ch4_live_api import ApiError, LiveApi  # a sibling script, not a package

from scripts.lib import api_auth


API_PREFIX: Final = '/curation'
DEFAULT_API: Final = 'http://127.0.0.1:4603'
DEFAULT_TIMEOUT_S: Final = 3600
EVENT_WAIT_S: Final = 10.0
TERMINAL: Final = frozenset({'completed', 'completed_with_errors', 'failed', 'cancelled'})
METADATA_SCAN_KIND: Final = 'library_metadata_scan'
PEOPLE_GROUP_KIND: Final = 'library_people_group'
FAILURE_PAGE: Final = 500
MAX_FAILURES: Final = 2000
PHOTO_PAGE: Final = 500
MAX_SEND: Final = 5000  # `LibrarySelection.image_ids` takes at most this many
PROJECT_LIMIT: Final = 200
ACTIVE_POLL_S: Final = 2.0
ACTIVE_TIMEOUT_S: Final = 300.0  # a project builds its tables and vector spaces first


def project_row(api: LiveApi, slug: str) -> dict[str, Any] | None:
    """The served row of project `slug`, or None."""
    payload = api.get(f'{API_PREFIX}/projects?limit={PROJECT_LIMIT}&include_archived=true')
    return next((p for p in payload['projects'] if p['slug'] == slug), None)


def wait_active(
    api: LiveApi,
    slug: str,
    timeout_s: float = ACTIVE_TIMEOUT_S,
    clock: Any = time.monotonic,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    """The row of project `slug` once its status is `active`; a `building` project is waited for
    (the source routes answer `409 project_building` until then). Bounded by `timeout_s`; a project
    that failed, or never becomes active, is an error naming its status."""
    deadline = clock() + timeout_s
    while True:
        row = project_row(api, slug)
        if row is None:
            raise ApiError(404, 'GET', f'{API_PREFIX}/projects', f'no project {slug!r}')
        if row['status'] == 'active':
            return row
        if row['status'] != 'building' or clock() >= deadline:
            raise ApiError(
                409, 'GET', f'{API_PREFIX}/projects', f'project {slug!r} is {row["status"]!r}'
            )
        sleep(ACTIVE_POLL_S)


def create_project(api: LiveApi, slug: str, kind: str, display_name: str | None) -> dict[str, Any]:
    """Create `slug` under a fresh Idempotency-Key. A key derived from the slug would replay the first
    create's job after that project was deleted and the slug made again (409 `idempotency_key_spent`);
    the caller checks that the project does not exist yet (`project_row`) and that is the rerun
    safety, the key only covers a retry of this one request."""
    key = str(uuid.uuid4())
    body = {'slug': slug, 'display_name': display_name or slug, 'kind': kind}
    answer = api.post(f'{API_PREFIX}/projects', body, {'Idempotency-Key': key})
    row: dict[str, Any] = answer['project']
    return row


def ensure_project(api: LiveApi, slug: str, kind: str, display_name: str | None) -> dict[str, Any]:
    """The project `slug` as it is served, made first when it does not exist (a rerun is safe)."""
    return project_row(api, slug) or create_project(api, slug, kind, display_name)


def ensure_source(
    api: LiveApi, prefix: str, name: str, folder: str, extensions: list[str] | None
) -> dict[str, Any]:
    """The folder source called `name` of the project: the existing one when it names the same
    folder, else a new one. A name taken by another folder is an error, never a silent reuse."""
    listed = api.get(f'{prefix}/ingest/sources')['items']
    same = next((s for s in listed if s['name'] == name), None)
    if same is not None:
        if same.get('folder') != folder:
            raise ApiError(
                409, 'POST', f'{prefix}/ingest/sources', f'source {name!r} is another folder'
            )
        return dict(same)
    body: dict[str, Any] = {'name': name, 'backend': 'folder', 'folder': folder}
    if extensions:
        body['extensions'] = extensions
    created: dict[str, Any] = api.post(f'{prefix}/ingest/sources', body)
    return created


def wait_for_run(
    api: LiveApi, prefix: str, run_id: str, timeout_s: float, clock: Any = time.monotonic
) -> tuple[dict[str, Any], bool]:
    """The run once it has ended, or as it stands when `timeout_s` has passed (second value True)."""
    deadline = clock() + timeout_s
    while True:
        run: dict[str, Any] = api.get(f'{prefix}/ingest/bulk/{run_id}')
        if run['status'] in TERMINAL:
            return run, False
        remaining = deadline - clock()
        if remaining <= 0:
            return run, True
        api.wait_event(f'{prefix}/events', min(EVENT_WAIT_S, remaining))


def jobs_of_kind(api: LiveApi, prefix: str, kind: str) -> list[dict[str, Any]]:
    """The project's newest jobs of `kind` (newest first)."""
    items: list[dict[str, Any]] = api.get(f'{prefix}/jobs?kind={kind}&limit=50')['items']
    return items


def wait_for_job(
    api: LiveApi,
    prefix: str,
    kind: str,
    known: set[str],
    timeout_s: float,
    clock: Any = time.monotonic,
) -> dict[str, Any] | None:
    """The job of `kind` the run started (one not in `known`) once it has ended, as
    `{job_id, status, result, timed_out}`; `None` when the run started none."""
    deadline = clock() + timeout_s
    while True:
        new = [j for j in jobs_of_kind(api, prefix, kind) if j['id'] not in known]
        if not new:
            return None
        job = new[0]
        ended = job['status'] in TERMINAL
        remaining = deadline - clock()
        if ended or remaining <= 0:
            return {
                'job_id': job['id'],
                'status': job['status'],
                'result': job['result'],
                'timed_out': not ended,
            }
        api.wait_event(f'{prefix}/events', min(EVENT_WAIT_S, remaining))


def read_failures(api: LiveApi, prefix: str, run_id: str) -> tuple[list[dict[str, Any]], int]:
    """Up to `MAX_FAILURES` failures, each with its path and the served reason, and the total."""
    found: list[dict[str, Any]] = []
    total = 0
    while len(found) < MAX_FAILURES:
        page = api.get(
            f'{prefix}/ingest/bulk/{run_id}/failures?offset={len(found)}&limit={FAILURE_PAGE}'
        )
        total = page['total']
        found += page['items']
        if not page['items'] or len(found) >= total:
            break
    return found[:MAX_FAILURES], total


def run_folder(
    api: LiveApi, args: argparse.Namespace, clock: Any = time.monotonic
) -> tuple[dict[str, Any], int]:
    row = project_row(api, args.project)
    if row is None and args.create:
        row = create_project(api, args.project, args.create, None)
    if row is None:
        raise ApiError(404, 'GET', f'{API_PREFIX}/projects', f'no project {args.project!r}')
    if row['status'] != 'active':
        row = wait_active(api, args.project)
    prefix = row['prefix']
    name = args.name or Path(args.folder).name or 'folder'
    source = ensure_source(api, prefix, name, args.folder, args.extensions)
    is_library = row.get('kind') == 'library'
    known = {j['id'] for j in jobs_of_kind(api, prefix, METADATA_SCAN_KIND)}
    known_groups = (
        {j['id'] for j in jobs_of_kind(api, prefix, PEOPLE_GROUP_KIND)} if is_library else set()
    )
    started = time.monotonic()
    run = api.post(f'{prefix}/ingest/sources/{source["source_id"]}/run')
    final, timed_out = wait_for_run(api, prefix, run['run_id'], args.timeout, clock)
    progress = final['progress']
    failures: list[dict[str, Any]] = []
    failures_total = 0
    if progress['failed'] or final['status'] != 'completed':
        failures, failures_total = read_failures(api, prefix, run['run_id'])
    report = {
        'project': args.project,
        'source_id': source['source_id'],
        'run_id': run['run_id'],
        'status': final['status'],
        'progress': progress,
        'failures': failures,
        'failures_total': failures_total,
        'elapsed_s': round(time.monotonic() - started, 1),
        'timed_out': timed_out,
        'metadata_scan': None,
    }
    if timed_out:
        return report, 3
    scan = wait_for_job(api, prefix, METADATA_SCAN_KIND, known, args.timeout, clock)
    report['metadata_scan'] = scan
    if scan is not None:
        summary = api.get(f'{prefix}/library')
        report['library'] = {k: summary[k] for k in ('videos_total', 'tracks_total')}
        if scan['timed_out']:
            return report, 3
    people = None
    if is_library:
        people = wait_for_job(api, prefix, PEOPLE_GROUP_KIND, known_groups, args.timeout, clock)
        report['people'] = people
        report['people_status'] = api.get(f'{prefix}/library/people/grouping/status')
        if people is not None and people['timed_out']:
            return report, 3
    ok = (
        final['status'] == 'completed'
        and not progress['failed']
        and (scan is None or scan['status'] == 'completed')
        and (people is None or people['status'] == 'completed')
    )
    return report, 0 if ok else 1


def first_photo_ids(api: LiveApi, prefix: str, count: int) -> list[str]:
    """The first `count` photos of the timeline, newest month first, read page by page."""
    ids: list[str] = []
    months = api.get(f'{prefix}/library/timeline/buckets?granularity=month')['buckets']
    for month in months:
        cursor: str | None = None
        while len(ids) < count and month.get('count', 0) > 0:
            query = f'bucket={month["key"]}&limit={min(PHOTO_PAGE, count - len(ids))}'
            page = api.get(
                f'{prefix}/library/timeline/photos?{query}'
                + (f'&cursor={cursor}' if cursor else '')
            )
            ids += [p['image_id'] for p in page['photos']]
            cursor = page.get('next_cursor')
            if cursor is None:
                break
        if len(ids) >= count:
            break
    return ids[:count]


def send_photos(api: LiveApi, args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if not 0 < args.count <= MAX_SEND:
        raise ApiError(0, 'send', '--count', f'--count must be 1..{MAX_SEND}')
    source = project_row(api, args.project)
    if source is None:
        raise ApiError(404, 'GET', f'{API_PREFIX}/projects', f'no project {args.project!r}')
    ids = first_photo_ids(api, source['prefix'], args.count)
    body = {
        'selection': {'image_ids': ids},
        'target': {'slug': args.target},
        'dry_run': args.dry_run,
    }
    answer = api.post(f'{source["prefix"]}/library/send_to_project', body)
    return {
        'project': args.project,
        'target': args.target,
        'selected': len(ids),
        'answer': answer,
    }, 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--api', default=os.environ.get('OP_API', DEFAULT_API))
    api_auth.add_api_key_argument(parser)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('create', help='create a library or workspace project')
    create.add_argument('slug')
    create.add_argument('--kind', choices=('library', 'workspace'), required=True)
    create.add_argument('--display-name')
    run = sub.add_parser('run', help='add a folder source to a project, run it, wait, report')
    run.add_argument('--project', required=True)
    run.add_argument(
        '--folder', required=True, help='a path the API can read, under its source root'
    )
    run.add_argument(
        '--create', choices=('library', 'workspace'), help='make the project if missing'
    )
    run.add_argument('--name', help='the source name (default: the folder name)')
    run.add_argument('--extensions', type=lambda t: [e for e in t.split(',') if e])
    run.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT_S)
    send = sub.add_parser('send', help='send the first N photos of a library to a project')
    send.add_argument('--project', required=True)
    send.add_argument('--target', required=True)
    send.add_argument('--count', type=int, required=True)
    send.add_argument('--dry-run', action='store_true')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
        if args.command == 'create':
            report, code = ensure_project(api, args.slug, args.kind, args.display_name), 0
        elif args.command == 'run':
            report, code = run_folder(api, args)
        else:
            report, code = send_photos(api, args)
    except ApiError as exc:
        sys.stderr.write(f'ch4_load_library: {exc}\n')
        return 2
    sys.stdout.write(json.dumps(report, indent=2) + '\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
