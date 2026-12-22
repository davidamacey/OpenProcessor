#!/usr/bin/env python3
"""The public data the browser tiers of a test round read on the fresh install (stage `installs-fresh-seed`).

The acceptance run deletes what it made, so the install the live browser tests open would hold nothing. This
tool does the three parts of the seed that are not another tool's: the folder of public files the install mounts,
the documents a person makes by hand, and the check of what the tests will find. Everything goes through the
product's own routes (`contracts/openapi/curation.json`); nothing reads the database.

    round_seed.py folder --out DIR --photos DIR [--count N] [--clip FILE ...] [--faces DIR] [--require-faces]
    round_seed.py documents --api URL --library SLUG --workspace SLUG [--people FILE] [--timeout SECONDS]
    round_seed.py check --api URL --library SLUG --workspace SLUG [--wait SECONDS]

`folder` writes `DIR/library` and `DIR/clips`, the two folders the install reads through its extra source root.
Never a private set:
- the last N photos of a public set (COCO, `data/samples/coco_va/images`): the acceptance run fills the seed
  workspace with the set's first 100 (`IMAGE_COUNT` of `scripts/release/acceptance_run.sh`), and a library photo
  sent there must be new to it (a duplicate keeps the workspace's own copy,
  `src/services/projects/combine/record_copy.py`). Each copy carries the seed's place and day in its Exif (the
  picture is not re-encoded): a send copies what the file holds, not a place set in the library, and COCO photos
  carry none;
- the COCO photo whose plate the seed reads (`PLATE_FILE`), a truck whose plate is legible;
- with `--faces DIR` (the Wikimedia Commons face set, `scripts/datasets/fetch_commons_faces.py`: `labels.jsonl` names
  each file's person and licence) the public-domain photos of the one person with the most of them, in
  `library/people`: grouping makes a person only of three or more faces that match
  (`src/domain/person_identity.py` `MIN_PERSON_FACES`), and COCO's strangers never do;
- a GPS track, `library/tracks/seed-walk.gpx`, a short walk at the seed's place on the seed's day: the library's
  metadata scan reads GPX files of its folder as tracks (`src/services/library/metadata/scan.py`);
- each clip in `DIR/clips`.

`documents` works as the owner (`OP_API_KEY`). In the workspace it makes the config documents the settings screens
open by name and serves a region profile (`round_seed_workspace.py`). In the library it places its first photos
(`POST .../library/media/location`) and gives each a time (`.../media/capture_time`): one long evening over
midnight of 36 photos five minutes apart and four short days of four, so the evening is an event that stands out
(`src/domain/event_standout.py`: many more photos than a usual day and two calendar days) and is big enough for an
event memory (`minimums.event_photos`), and the photos, more than two years old, also make a "rediscover" memory.
It makes an album, a stack, an exclusion rule, a smart album and a
share link with a custom address (the bodies of `frontend/e2e/fixtures/live_seeds.py`), reads the plate of
`PLATE_FILE` as a person would (`POST .../photos/{id}/plate_text`, which makes the vehicle: the plate detector is not
published, `export/model_sources.py`), sends the placed photos to the workspace (which must have a map after it),
runs the region stage there until a region reads rejected, starts the events, meanings and memories builds and
lays out a contact sheet of the album (a print), waiting for each job. With `--people FILE`
(the state file of the accounts kit, `scripts/bench/accounts_eval.py --row bootstrap`: its second person, that
person's key and library) the second person shares an album with the owner and makes the owner a partner, the
two screens under `/shared`. Each step is tried; the report on stdout is `{"steps": {name: "ok" | reason}}`.

`check` reads what the read-only sweep and the data tests of `frontend/e2e/live` will ask for: every route of the
sweep with a real id (`frontend/e2e/fixtures/live_routes.py`, the same resolver) and the data the other tests skip
without (a video, a map of the library and of the workspace, clusters, images, a region profile, a region the
verifier rejected). Derived lists fill after their jobs, so the check is repeated while a job of the library or
the workspace is active, at most `--wait` seconds. A gap no wait can fill (a route whose id read is refused, a
project that is not served, no region profile) ends it at once.
The report is `{"missing_routes": [...], "missing_data": [...]}`: under the round's strict mode each line is a test
that will fail, named here in seconds and not after the sweep.

Exit codes: 0 done and nothing missing, 1 a step failed or something is missing, 2 a usage or API error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import shutil
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote


REPO: Final = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / 'scripts' / 'validation'))
sys.path.insert(0, str(REPO))
import round_seed_workspace as workspace  # a sibling script, not a package
from ch4_live_api import ApiError, LiveApi  # same
from ch4_load_library import first_photo_ids  # same

from scripts.datasets._common import FetchError
from scripts.datasets.fetch_library_base import restore_exif
from scripts.lib import api_auth
from src.domain.person_identity import MIN_PERSON_FACES


API_PREFIX: Final = '/curation'
PHOTO_SUFFIXES: Final = ('.jpg', '.jpeg')
DEFAULT_COUNT: Final = 60
TERMINAL: Final = frozenset({'completed', 'completed_with_errors', 'failed', 'cancelled'})
EVENT_WAIT_S: Final = 10.0
CHECK_GAP_S: Final = 15.0
# What no wait can fill: a route line that says one of these, or the data line of the region profile (the
# `documents` step activates it; no job does).
NO_WAIT_ROUTES: Final = ('reading its id failed: HTTP Error', 'no id source is defined')
NO_REGION_PROFILE: Final = 'the workspace serves no region profile'
# Where the seeded photos are placed: the example of the contract's own LocationRequest (Lisbon). Neutral values,
# nothing of a real library.
PLACE: Final = {'lat': 38.7223, 'lon': -9.1393}
# When they were taken: an evening over midnight, then four short days three days apart; five minutes between two
# photos keeps each run one event and every photo its own moment (look-alikes within 10 s are thinned). Local
# wall-clock time, without a zone, as the capture-time route takes it.
EVENING_START: Final = dt.datetime.fromisoformat('2024-06-01T22:00:00')
EVENING_PHOTOS: Final = 36
SHORT_DAYS: Final = 4
SHORT_DAY_PHOTOS: Final = 4
STEP: Final = dt.timedelta(minutes=5)
SEED_PHOTOS: Final = EVENING_PHOTOS + SHORT_DAYS * SHORT_DAY_PHOTOS
ALBUM_TITLE: Final = 'gate album'
SHARED_ALBUM_TITLE: Final = 'gate shared album'
RULE_CLASS: Final = 'person'
# The plate a person reads on a public photo: COCO 2017 val 000000018837, a green truck whose yellow plate
# reads 77-6921 (box measured on the 640 x 480 file).
PLATE_FILE: Final = '000000018837.jpg'
PLATE_BOX: Final = (0.17, 0.773, 0.252, 0.843)
PLATE_TEXT: Final = '77-6921'
PRINT_TITLE: Final = 'gate contact sheet'
FACE_PHOTOS: Final = 8
FACE_LICENCES: Final = frozenset({'Public domain', 'CC0'})
NO_FACES: Final = (
    'OP_R3_SEED_FACES is unset, or its labels.jsonl lists no public-domain photo of a person with three '
    'or more photos'
)
TRACK_FILE: Final = 'seed-walk.gpx'
TRACK_POINTS: Final = 20
TRACK_START: Final = dt.datetime(2024, 6, 1, 18, 0, tzinfo=dt.UTC)


class SeedError(Exception):
    """A step that cannot do its part; the text is the reason the report shows."""


def _load(name: str, path: Path) -> Any:
    """A module of the frontend's e2e fixtures by its file (standard library only): a `fixtures` package of
    another tree may already be imported under that name."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SeedError(f'cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FIXTURES: Final = REPO / 'frontend' / 'e2e' / 'fixtures'
live_seeds = _load('live_seeds', FIXTURES / 'live_seeds.py')


# -- folder ---------------------------------------------------------------------------------------------


def face_photos(faces: Path) -> list[Path]:
    """The public-domain photos of the person of `faces/labels.jsonl` who has the most of them, at most
    `FACE_PHOTOS`, in the set's order."""
    by_person: dict[str, list[Path]] = defaultdict(list)
    for line in (faces / 'labels.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row.get('licence') in FACE_LICENCES:
            by_person[row['identity']].append(faces / row['path'])
    if not by_person:
        raise SeedError(f'{faces}/labels.jsonl lists no public-domain photo')
    person = max(sorted(by_person), key=lambda name: len(by_person[name]))
    chosen = sorted(by_person[person])[:FACE_PHOTOS]
    missing = [str(p) for p in chosen if not p.is_file()]
    if missing:
        raise SeedError(f'no such face photo: {", ".join(missing)}')
    return chosen


def track_gpx() -> str:
    """A GPX 1.1 walk of `TRACK_POINTS` points, 30 s apart, north-east from `PLACE`."""
    points = []
    for i in range(TRACK_POINTS):
        at = (TRACK_START + dt.timedelta(seconds=30 * i)).strftime('%Y-%m-%dT%H:%M:%SZ')
        lat, lon = PLACE['lat'] + 0.0005 * i, PLACE['lon'] + 0.0005 * i
        points.append(f'<trkpt lat="{lat:.6f}" lon="{lon:.6f}"><time>{at}</time></trkpt>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="round_seed" xmlns="http://www.topografix.com/GPX/1/1">'
        f'<trk><name>seed walk</name><trkseg>{"".join(points)}</trkseg></trk></gpx>\n'
    )


def _placed(src: Path, dest: Path) -> None:
    """`src` (a JPEG) with the seed's place and day in its Exif; the picture is not re-encoded."""
    fields = {'capture_time': EVENING_START.isoformat(), **PLACE}
    dest.write_bytes(restore_exif(src.read_bytes(), fields))


def _copy(
    files: list[Path], folder: Path, write: Callable[[Path, Path], object] = shutil.copyfile
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for src in files:
        dest = folder / src.name
        if not dest.exists():
            write(src, dest)


def build_folder(
    out: Path,
    photos: Path,
    count: int,
    clips: list[Path],
    faces: Path | None = None,
    *,
    require_faces: bool = False,
) -> dict[str, int]:
    """Write the seed folder (see the module text); the count of each kind of file."""
    every = sorted(p for p in photos.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    found = every[-count:] if count > 0 else []
    found += [p for p in every if p.name == PLATE_FILE and p not in found]
    if not found:
        raise SeedError(f'{photos} holds no photo ({", ".join(PHOTO_SUFFIXES)})')
    missing = [str(c) for c in clips if not c.is_file()]
    if missing:
        raise SeedError(f'no such clip: {", ".join(missing)}')
    people = face_photos(faces) if faces else []
    if require_faces and len(people) < MIN_PERSON_FACES:
        raise SeedError(NO_FACES)
    _copy(found, out / 'library', _placed)
    _copy(clips, out / 'clips')
    _copy(people, out / 'library' / 'people')
    (out / 'library' / 'tracks').mkdir(parents=True, exist_ok=True)
    (out / 'library' / 'tracks' / TRACK_FILE).write_text(track_gpx(), encoding='utf-8')
    return {'photos': len(found), 'clips': len(clips), 'faces': len(people), 'tracks': 1}


# -- documents ------------------------------------------------------------------------------------------


def prefix_of(slug: str) -> str:
    return f'{API_PREFIX}/projects/{quote(slug, safe="")}'


def photo_ids(api: LiveApi, prefix: str, want: int) -> list[str]:
    """The ids of the first `want` photos of the library's timeline, newest month first."""
    ids: list[str] = first_photo_ids(api, prefix, want)
    if len(ids) < 2:
        raise SeedError(f'the library has {len(ids)} photo(s) on its timeline; the seed needs 2')
    return ids


def moment_times(count: int) -> list[str]:
    """The local capture time of each of the first `count` seeded photos (see `EVENING_START`)."""
    times = [EVENING_START + i * STEP for i in range(EVENING_PHOTOS)]
    for day in range(1, SHORT_DAYS + 1):
        start = EVENING_START.replace(hour=10) + dt.timedelta(days=3 * day)
        times += [start + i * STEP for i in range(SHORT_DAY_PHOTOS)]
    return [t.isoformat(timespec='seconds') for t in times[:count]]


def wait_until(
    api: LiveApi, prefix: str, pending: Callable[[], str | None], timeout_s: float
) -> None:
    """Return when `pending()` returns None (until then it says what is still going on), woken by the
    project's event stream; SeedError after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while (state := pending()) is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SeedError(f'{state} after {timeout_s:.0f} s')
        api.wait_event(f'{prefix}/events', min(EVENT_WAIT_S, remaining))


def wait_job(api: LiveApi, prefix: str, job_id: str | None, timeout_s: float) -> None:
    """Wait for the job an act started (None: the act was done at once) and require that it completed."""
    if not job_id:
        return

    def pending() -> str | None:
        status = api.get(f'{prefix}/jobs/{job_id}')['status']
        if status not in TERMINAL:
            return f'job {job_id} is still {status}'
        if status != 'completed':
            raise SeedError(f'job {job_id} ended {status}')
        return None

    wait_until(api, prefix, pending, timeout_s)


def wait_region(api: LiveApi, prefix: str, timeout_s: float) -> None:
    """Wait until the region worker has nothing left in the project (`GET .../ingest/region_drain`)."""

    def pending() -> str | None:
        drained = api.get(f'{prefix}/ingest/region_drain')['drained']
        return None if drained else 'the region stage is still working'

    wait_until(api, prefix, pending, timeout_s)


def album_titled(api: LiveApi, prefix: str, title: str) -> str | None:
    """The id of the library's album `title`, or None."""
    albums = api.get(f'{prefix}/library/albums?limit=200').get('albums') or []
    found = next((a for a in albums if a.get('title') == title), None)
    return None if found is None else str(found['album_id'])


def ensure_album(api: LiveApi, prefix: str, title: str, ids: list[str], timeout_s: float) -> str:
    """The album `title` of the library, made and filled when it is not there; its id."""
    found = album_titled(api, prefix, title)
    if found is not None:
        return found
    album_id = str(api.post(f'{prefix}/library/albums', {'title': title})['album_id'])
    added = api.post(
        f'{prefix}/library/albums/{album_id}/photos', {'selection': {'image_ids': ids}}
    )
    wait_job(api, prefix, added.get('job_id'), timeout_s)
    return album_id


def photo_named(api: LiveApi, prefix: str, file_name: str) -> str:
    """The id of the library's photo whose file is `file_name` (the photo's details name its file)."""
    for image_id in first_photo_ids(api, prefix, 5000):
        if api.get(f'{prefix}/library/photos/{image_id}').get('file_name') == file_name:
            return str(image_id)
    raise SeedError(f'the library holds no photo {file_name}')


def owner_steps(
    api: LiveApi, prefix: str, ids: list[str], timeout_s: float
) -> list[tuple[str, Callable[[], None]]]:
    """What the owner does by hand in the library, in order; each entry is one line of the report."""

    def media_act(route: str, body: dict[str, Any], chosen: list[str]) -> None:
        done = api.post(
            f'{prefix}/library/media/{route}', {'selection': {'media_ids': chosen}, **body}
        )
        wait_job(api, prefix, done.get('job_id'), timeout_s)

    def capture_times() -> None:
        for image_id, taken in zip(ids, moment_times(len(ids)), strict=True):
            media_act('capture_time', {'set_taken_local': taken}, [image_id])

    def stack() -> None:
        if not (api.get(f'{prefix}/library/stacks?limit=1').get('stacks') or []):
            api.post(f'{prefix}/library/stacks', {'image_ids': ids[-2:]})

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

    def smart_album() -> None:
        live_seeds.ensure_seed(
            live_seeds.SMART_ALBUM, prefix, api.get, workspace.live_seed_post(api)
        )

    def share_link() -> None:
        live_seeds.ensure_share_link(prefix, ids[0], api.get, workspace.live_seed_post(api))

    def plate() -> None:
        image_id = photo_named(api, prefix, PLATE_FILE)
        route = f'{prefix}/library/photos/{image_id}/plate_text'
        if any(r.get('text') == PLATE_TEXT for r in api.get(route).get('readings') or []):
            return
        api.post(route, {'bbox_norm': list(PLATE_BOX), 'text': PLATE_TEXT})

    return [
        ('place', lambda: media_act('location', PLACE, ids)),
        ('capture_time', capture_times),
        ('album', album),
        ('stack', stack),
        ('exclusion_rule', rule),
        ('smart_album', smart_album),
        ('share_link', share_link),
        ('plate_reading', plate),
    ]


def build_steps(
    api: LiveApi, prefix: str, timeout_s: float
) -> list[tuple[str, Callable[[], None]]]:
    """The jobs that derive the library's lists from what the owner did, then a print of the album."""

    def build(route: str, body: dict[str, Any]) -> None:
        wait_job(api, prefix, api.post(f'{prefix}/library/{route}', body)['id'], timeout_s)

    def contact_sheet() -> None:
        if api.get(f'{prefix}/library/prints?limit=1').get('prints'):
            return
        album_id = album_titled(api, prefix, ALBUM_TITLE)
        if album_id is None:
            raise SeedError(f'the library has no album {ALBUM_TITLE!r} to print')
        body = {
            'kind': 'contact_sheet',
            'profile_id': 'office',
            'page_size_id': 'a4_portrait',
            'source': {'album_id': album_id},
            'options': {'kind': 'contact_sheet'},
            'title': PRINT_TITLE,
        }
        wait_job(api, prefix, api.post(f'{prefix}/library/prints', body)['job_id'], timeout_s)

    return [
        ('events', lambda: build('events/rebuild', {'scope': 'full'})),
        ('meanings', lambda: build('meanings/build', {})),
        ('memories', lambda: build('memories/build', {})),
        ('print', contact_sheet),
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
        except (ApiError, SeedError, KeyError, TypeError, RuntimeError) as exc:
            report[name] = f'{type(exc).__name__}: {exc}'[:400]
        else:
            report[name] = 'ok'
    return report


def document_steps(
    owner: LiveApi, library: str, workspace_slug: str, ids: list[str], timeout_s: float
) -> list[tuple[str, Callable[[], None]]]:
    """Every step of the owner, in order: the workspace's documents first (its region profile must be served
    before the region stage runs), the owner's acts in the library, the send, the region stage over what
    arrived, then the builds."""
    lib, ws = prefix_of(library), prefix_of(workspace_slug)

    def wait(job_id: str | None) -> None:
        wait_job(owner, lib, job_id, timeout_s)

    return [
        *workspace.workspace_steps(owner, ws, live_seeds),
        *owner_steps(owner, lib, ids, timeout_s),
        workspace.send_step(owner, lib, ws, workspace_slug, ids, wait),
        workspace.region_step(owner, ws, lambda: wait_region(owner, ws, timeout_s)),
        *build_steps(owner, lib, timeout_s),
    ]


def seed_documents(args: argparse.Namespace) -> dict[str, str]:
    owner = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
    ids = photo_ids(owner, prefix_of(args.library), SEED_PHOTOS)
    steps = document_steps(owner, args.library, args.workspace, ids, args.timeout)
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
        (NO_REGION_PROFILE, lambda: api.get(f'{ws}/health').get('region_profile')),
        (
            'the workspace has no region the verifier rejected',
            lambda: api.get(f'{ws}/review/regions?region_status=verify_rejected&limit=1').get(
                'items'
            ),
        ),
    ]
    return [text for text, probe in probes if not probe()]


def job_active(api: LiveApi, *slugs: str) -> bool:
    """Whether one of the projects has a job queued or running, so a list may still fill."""
    for slug in slugs:
        try:
            page = api.get(f'{prefix_of(slug)}/jobs?status=queued&status=running&limit=1')
        except ApiError as exc:
            if exc.status != 404:
                raise
            continue  # the project is not served: the reading of its routes names it
        if page.get('items'):
            return True
    return False


def fillable(report: dict[str, list[str]]) -> bool:
    """Whether the report names only gaps a running job can still fill."""
    refused = any(mark in line for line in report['missing_routes'] for mark in NO_WAIT_ROUTES)
    return any(report.values()) and not refused and NO_REGION_PROFILE not in report['missing_data']


def check(args: argparse.Namespace) -> dict[str, list[str]]:
    """Read until nothing is missing, no job can fill what is, or `--wait` passed; the last reading is the
    report."""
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
        # asked before the lists are read: a job that ends between the two cannot hide what it filled
        busy = job_active(api, args.library, args.workspace)
        try:
            routes = missing_routes(live_routes, args.api, environ)
        except live_routes.LiveRoutesError as exc:  # a named project is not served
            return {'missing_routes': [str(exc)], 'missing_data': []}
        data = missing_data(api, args.library, args.workspace)
        report = {'missing_routes': routes, 'missing_data': data}
        if not (busy and fillable(report)) or time.monotonic() >= deadline:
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
    folder.add_argument('--faces', type=Path, help='the Commons face set (its labels.jsonl)')
    folder.add_argument(
        '--require-faces',
        action='store_true',
        help='fail when the face set gives no person grouping can make (the browser tiers need one)',
    )
    documents = sub.add_parser('documents', help='make the documents of the library and workspace')
    documents.add_argument('--people', type=Path, help='the state file of the accounts kit')
    documents.add_argument('--timeout', type=float, default=900.0)
    checked = sub.add_parser('check', help='list what the browser tests will not find')
    checked.add_argument('--wait', type=float, default=600.0)
    for command in (documents, checked):
        command.add_argument('--api', required=True)
        command.add_argument('--library', required=True)
        command.add_argument('--workspace', required=True)
        api_auth.add_api_key_argument(command)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == 'folder':
            report: dict[str, Any] = build_folder(
                args.out,
                args.photos,
                args.count,
                args.clip,
                args.faces,
                require_faces=args.require_faces,
            )
            failed = False
        elif args.command == 'documents':
            report = {'steps': seed_documents(args)}
            failed = any(v != 'ok' for v in report['steps'].values())
        else:
            report = check(args)
            failed = any(report.values())
    except (ApiError, SeedError, FetchError, api_auth.ApiKeyError, OSError) as exc:
        sys.stderr.write(f'round_seed: {exc}\n')
        return 2
    sys.stdout.write(json.dumps(report, indent=2) + '\n')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
