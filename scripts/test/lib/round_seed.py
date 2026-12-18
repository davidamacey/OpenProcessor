#!/usr/bin/env python3
"""The public data the browser tiers of a test round read on the fresh install (stage `installs-fresh-seed`).

The acceptance run deletes what it made, so the install the live browser tests open would hold nothing. This
tool does the three parts of the seed that are not another tool's: the folder of public files the install mounts,
the documents of the library a person makes by hand, and the check of what the tests will find. Everything goes
through the product's own routes (`contracts/openapi/curation.json`); nothing reads the database.

    round_seed.py folder --out DIR --photos DIR [--count N] [--clip FILE ...]
    round_seed.py documents --api URL --library SLUG [--people FILE] [--timeout SECONDS]
    round_seed.py check --api URL --library SLUG --workspace SLUG [--wait SECONDS]

`folder` copies the first N photos of a public set (COCO, `data/samples/coco_va/images`) into `DIR/library` and
each clip into `DIR/clips`: the two folders the install reads through its extra source root. Never a private set.

`documents` works on the loaded library as its owner (`OP_API_KEY`): it places its first photos (`POST
.../library/media/location`) and gives them a time (`.../media/capture_time`), since COCO photos carry neither
and the map, the events and the memories need both; makes an album, a stack and an exclusion rule when the library
has none; and starts the events, meanings and memories builds and waits for each job. With `--people FILE` (the
state file of the accounts kit, `scripts/bench/accounts_eval.py --row bootstrap`: its second person, that
person's key and library) the second person shares an album with the owner and makes the owner a partner, the two
screens under `/shared`. Each step is tried; the report on stdout is `{"steps": {name: "ok" | reason}}`.

`check` reads what the read-only sweep and the data tests of `frontend/e2e/live` will ask for: every route of the
sweep with a real id (`frontend/e2e/fixtures/live_routes.py`, the same resolver) and the data the other tests skip
without (a video, a map of the library and of the workspace, clusters, images, a region profile, a region the
verifier rejected). Derived lists fill after their jobs, so the check is repeated until `--wait` seconds passed.
The report is `{"missing_routes": [...], "missing_data": [...]}`: under the round's strict mode each line is a test
that will fail, named here in seconds and not after the sweep.

Exit codes: 0 done and nothing missing, 1 a step failed or something is missing, 2 a usage or API error.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote


REPO: Final = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts' / 'validation'))
sys.path.insert(0, str(REPO))
from ch4_live_api import ApiError, LiveApi  # a sibling script, not a package

from scripts.lib import api_auth


API_PREFIX: Final = '/curation'
PHOTO_SUFFIXES: Final = ('.jpg', '.jpeg')
DEFAULT_COUNT: Final = 60
SEED_PHOTOS: Final = 24  # the photos the documents name
TERMINAL: Final = frozenset({'completed', 'completed_with_errors', 'failed', 'cancelled'})
EVENT_WAIT_S: Final = 10.0
CHECK_GAP_S: Final = 15.0
# Where the seeded photos are placed and when they were taken: the example of the contract's own LocationRequest
# (Lisbon) and one ordinary day. Neutral values, nothing of a real library.
PLACE: Final = {'lat': 38.7223, 'lon': -9.1393}
TAKEN_LOCAL: Final = '2024-06-01T10:00:00'
ALBUM_TITLE: Final = 'gate album'
SHARED_ALBUM_TITLE: Final = 'gate shared album'
RULE_CLASS: Final = 'person'


class SeedError(Exception):
    """A step that cannot do its part; the text is the reason the report shows."""


# -- folder ---------------------------------------------------------------------------------------------


def build_folder(out: Path, photos: Path, count: int, clips: list[Path]) -> dict[str, int]:
    """Copy the first `count` photos of `photos` to `out/library` and the clips to `out/clips`."""
    found = sorted(p for p in photos.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)[:count]
    if not found:
        raise SeedError(f'{photos} holds no photo ({", ".join(PHOTO_SUFFIXES)})')
    missing = [str(c) for c in clips if not c.is_file()]
    if missing:
        raise SeedError(f'no such clip: {", ".join(missing)}')
    for folder, files in (('library', found), ('clips', clips)):
        (out / folder).mkdir(parents=True, exist_ok=True)
        for src in files:
            dest = out / folder / src.name
            if not dest.exists():
                shutil.copyfile(src, dest)
    return {'photos': len(found), 'clips': len(clips)}


# -- documents ------------------------------------------------------------------------------------------


def prefix_of(slug: str) -> str:
    return f'{API_PREFIX}/projects/{quote(slug, safe="")}'


def photo_ids(api: LiveApi, prefix: str, want: int) -> list[str]:
    """The ids of the first `want` photos of the library's timeline, month by month."""
    buckets = api.get(f'{prefix}/library/timeline/buckets?granularity=month').get('buckets') or []
    ids: list[str] = []
    for bucket in buckets:
        if len(ids) >= want or not bucket.get('count'):
            continue
        key = quote(str(bucket['key']), safe='')
        page = api.get(f'{prefix}/library/timeline/photos?bucket={key}&limit={want - len(ids)}')
        ids += [str(p['image_id']) for p in page.get('photos') or []]
    if len(ids) < 2:
        raise SeedError(f'the library has {len(ids)} photo(s) on its timeline; the seed needs 2')
    return ids


def wait_job(api: LiveApi, prefix: str, job_id: str | None, timeout_s: float) -> None:
    """Wait for the job an act started (None: the act was done at once) and require that it completed."""
    if not job_id:
        return
    deadline = time.monotonic() + timeout_s
    while True:
        status = api.get(f'{prefix}/jobs/{job_id}')['status']
        if status in TERMINAL:
            if status != 'completed':
                raise SeedError(f'job {job_id} ended {status}')
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SeedError(f'job {job_id} is still {status} after {timeout_s:.0f} s')
        api.wait_event(f'{prefix}/events', min(EVENT_WAIT_S, remaining))


def ensure_album(api: LiveApi, prefix: str, title: str, ids: list[str], timeout_s: float) -> str:
    """The album `title` of the library, made and filled when it is not there; its id."""
    albums = api.get(f'{prefix}/library/albums?limit=200').get('albums') or []
    found = next((a for a in albums if a.get('title') == title), None)
    if found is not None:
        return str(found['album_id'])
    album_id = str(api.post(f'{prefix}/library/albums', {'title': title})['album_id'])
    added = api.post(
        f'{prefix}/library/albums/{album_id}/photos', {'selection': {'image_ids': ids}}
    )
    wait_job(api, prefix, added.get('job_id'), timeout_s)
    return album_id


def owner_steps(
    api: LiveApi, prefix: str, ids: list[str], timeout_s: float
) -> list[tuple[str, Callable[[], None]]]:
    """What the owner does in the library, in order; each entry is one line of the report."""

    def media_act(route: str, body: dict[str, Any]) -> None:
        done = api.post(
            f'{prefix}/library/media/{route}', {'selection': {'media_ids': ids}, **body}
        )
        wait_job(api, prefix, done.get('job_id'), timeout_s)

    def stack() -> None:
        if not (api.get(f'{prefix}/library/stacks?limit=1').get('stacks') or []):
            api.post(f'{prefix}/library/stacks', {'image_ids': ids[:2]})

    def rule() -> None:
        if not (api.get(f'{prefix}/library/exclusions').get('rules') or []):
            body = {
                'subject_kind': 'class',
                'subject': {'class_name': RULE_CLASS},
                'level': 'show_less',
            }
            api.post(f'{prefix}/library/exclusions', body)

    def album() -> None:
        ensure_album(api, prefix, ALBUM_TITLE, ids[:8], timeout_s)

    def build(route: str, body: dict[str, Any]) -> None:
        wait_job(api, prefix, api.post(f'{prefix}/library/{route}', body)['id'], timeout_s)

    return [
        ('place', lambda: media_act('location', PLACE)),
        ('capture_time', lambda: media_act('capture_time', {'set_taken_local': TAKEN_LOCAL})),
        ('album', album),
        ('stack', stack),
        ('exclusion_rule', rule),
        ('events', lambda: build('events/rebuild', {'scope': 'full'})),
        ('meanings', lambda: build('meanings/build', {})),
        ('memories', lambda: build('memories/build', {})),
    ]


def second_person(people_file: Path) -> tuple[str, str, str]:
    """`(the owner's user id, the second person's key, that person's library)` of the accounts kit's state."""
    try:
        state = json.loads(people_file.read_text(encoding='utf-8'))
        owner_id = state['people']['a']['user_id']
        key = state['people']['b']['key']
        library = state['slugs']['b_lib']
    except (OSError, ValueError, KeyError) as exc:
        raise SeedError(
            f'{people_file} does not hold the second person of the accounts kit'
        ) from exc
    if not (owner_id and key and library):
        raise SeedError(f'{people_file} has no owner id, key or library of the second person')
    return owner_id, key, library


def share_steps(
    owner: LiveApi, other: LiveApi, owner_id: str, library: str, timeout_s: float
) -> list[tuple[str, Callable[[], None]]]:
    """What the second person shares with the owner, each only when the owner has none yet."""
    prefix = prefix_of(library)

    def album() -> None:
        if owner.get(f'{API_PREFIX}/shared').get('albums'):
            return
        ids = photo_ids(other, prefix, 4)
        album_id = ensure_album(other, prefix, SHARED_ALBUM_TITLE, ids, timeout_s)
        grant = {'user_id': owner_id, 'role': 'viewer'}
        other.post(f'{prefix}/library/albums/{album_id}/share/grants', grant)

    def partner() -> None:
        if owner.get(f'{API_PREFIX}/shared/partners').get('partners'):
            return
        other.post(f'{prefix}/library/partners', {'user_id': owner_id, 'details': 'keep'})

    return [('shared_album', album), ('partner', partner)]


def run_steps(steps: list[tuple[str, Callable[[], None]]]) -> dict[str, str]:
    """Run every step; one that fails does not stop the others."""
    report = {}
    for name, step in steps:
        try:
            step()
        except (ApiError, SeedError, KeyError, TypeError) as exc:
            report[name] = f'{type(exc).__name__}: {exc}'[:400]
        else:
            report[name] = 'ok'
    return report


def seed_documents(args: argparse.Namespace) -> dict[str, str]:
    owner = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
    prefix = prefix_of(args.library)
    steps = owner_steps(owner, prefix, photo_ids(owner, prefix, SEED_PHOTOS), args.timeout)
    if args.people:
        owner_id, key, library = second_person(args.people)
        headers = api_auth.auth_headers(api_auth.ApiKey(key), args.api)
        steps += share_steps(owner, LiveApi(args.api, headers), owner_id, library, args.timeout)
    return run_steps(steps)


# -- check ----------------------------------------------------------------------------------------------


def load_live_routes() -> Any:
    """The route resolver of the browser tests (standard library only, loaded from the frontend tree)."""
    sys.path.insert(0, str(REPO / 'frontend' / 'e2e'))
    from fixtures import live_routes

    return live_routes


def missing_routes(live_routes: Any, api_url: str, environ: dict[str, str]) -> list[str]:
    """One line per route of the sweep that has no real id, as the sweep's own resolver reads it."""
    swept = set(live_routes.sweep_routes()) - {live_routes.VIDEO_PAGE_ROUTE}
    found = live_routes.resolve_live(api_url, sorted(swept), environ)
    return [f'{r.pattern}: {r.reason}' for r in found if not r.resolved]


def missing_data(api: LiveApi, library: str, workspace: str) -> list[str]:
    """What the data tests of the live tiers skip without, one line each."""
    lib, ws = prefix_of(library), prefix_of(workspace)
    stats = api.get(f'{ws}/stats/dataset')
    probes: list[tuple[str, Callable[[], Any]]] = [
        (
            'the library has no video',
            lambda: api.get(f'{lib}/library/videos?limit=1').get('videos'),
        ),
        (
            'the library serves no map (no placed photo)',
            lambda: api.get(f'{lib}/library/map').get('available'),
        ),
        (
            'the workspace serves no map (no placed photo)',
            lambda: api.get(f'{ws}/map').get('available'),
        ),
        (
            'the workspace has no clusters',
            lambda: (stats.get('clusters') or {}).get('cluster_count'),
        ),
        ('the workspace has no images', lambda: api.get(f'{ws}/images?limit=1').get('total')),
        (
            'the workspace serves no region profile',
            lambda: api.get(f'{ws}/health').get('region_profile'),
        ),
        (
            'the workspace has no region the verifier rejected',
            lambda: api.get(f'{ws}/review/regions?region_status=verify_rejected&limit=1').get(
                'items'
            ),
        ),
    ]
    return [text for text, probe in probes if not probe()]


def check(args: argparse.Namespace) -> dict[str, list[str]]:
    """Read until nothing is missing or `--wait` passed; the last reading is the report."""
    live_routes = load_live_routes()
    key = api_auth.api_key(args).reveal()
    environ = {
        'OP_API_KEY': key,
        live_routes.LIBRARY_ENV: args.library,
        live_routes.WORKSPACE_ENV: args.workspace,
    }
    api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
    deadline = time.monotonic() + args.wait
    while True:
        report = {
            'missing_routes': missing_routes(live_routes, args.api, environ),
            'missing_data': missing_data(api, args.library, args.workspace),
        }
        if not any(report.values()) or time.monotonic() >= deadline:
            return report
        time.sleep(min(CHECK_GAP_S, max(0.0, deadline - time.monotonic())))


# -- command line ---------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest='command', required=True)
    folder = sub.add_parser('folder', help='copy the public photos and clips the install mounts')
    folder.add_argument('--out', type=Path, required=True)
    folder.add_argument('--photos', type=Path, required=True)
    folder.add_argument('--count', type=int, default=DEFAULT_COUNT)
    folder.add_argument('--clip', type=Path, action='append', default=[])
    documents = sub.add_parser('documents', help='make the documents of the loaded library')
    documents.add_argument('--people', type=Path, help='the state file of the accounts kit')
    documents.add_argument('--timeout', type=float, default=900.0)
    checked = sub.add_parser('check', help='list what the browser tests will not find')
    checked.add_argument('--workspace', required=True)
    checked.add_argument('--wait', type=float, default=600.0)
    for command in (documents, checked):
        command.add_argument('--api', required=True)
        command.add_argument('--library', required=True)
        api_auth.add_api_key_argument(command)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == 'folder':
            report: dict[str, Any] = build_folder(args.out, args.photos, args.count, args.clip)
            failed = False
        elif args.command == 'documents':
            report = {'steps': seed_documents(args)}
            failed = any(v != 'ok' for v in report['steps'].values())
        else:
            report = check(args)
            failed = any(report.values())
    except (ApiError, SeedError, api_auth.ApiKeyError, OSError) as exc:
        sys.stderr.write(f'round_seed: {exc}\n')
        return 2
    sys.stdout.write(json.dumps(report, indent=2) + '\n')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
