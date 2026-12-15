"""The isolation proof (projects_plan.md §10 P1): every scoped curation route, swept first as one
project and then as the other (alpha then beta, and beta then alpha), on a world that holds the
default workspace, alpha, beta and a library, touches only the bound project's rows, directories
and event stream. Its assertions are on behaviour, read from PostgreSQL and the file tree:

(a) every scoped route is called as project A; no response carries a public id (a uuid or 32-hex
    id found in the rows) of another project, nor another project's slug-derived marker, and every
    served URL is under A's prefix;
(b) after every write route, every other project's rows (count and an md5 of the rows, per table,
    over every project-scoped table found in the catalogue) are unchanged: a trigger on each table
    names the tables the route wrote to and those are digested again (``_touch_audit``);
(c) :func:`test_row_level_security_hides_every_foreign_row`: one direct check per table and pair
    of projects that the application role, under A's scope, reads none of the other's rows.

A sweep that checked nothing is red: the number of routes exercised, of responses scanned and of
digest comparisons that held rows are asserted.

Also, per route and pass:
- the bound project never drifts and no event reaches another project's stream or the global one;
- no 5xx unless listed in ``EXPECTED_5XX`` with a reason;
- a mutating route sends a valid body (a 422 means "unmapped body") and really writes (A's rows or
  dirs change) unless listed in ``NO_WRITE`` with a reason;
- every file a request adds to the derived-file store lies under the bound project's key
  (``projects/<key>/``); a read may cut a file, never under another project's key.
Across the second pass, the first project's directories are byte-for-byte unchanged, and so is the
listing of its derived files in the store (a route of the second project that erases them is a leak).

Routes are enumerated from the app's route table, so a route added later is covered automatically;
a new path parameter, streaming route or mutating route fails the test until it is mapped below.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _route_helpers import api_routes
from fastapi.testclient import TestClient

from curation.cross_project_leak._constants import (
    API,
    CLASS_NAMES,
    RECORD_IMAGES,
    RECORD_ITEMS,
    SCOPED,
    SLUGS,
    WRITE_ITEMS,
    crop_wire_id,
    image_id,
)
from curation.cross_project_leak._foreign_witness import (
    ForeignWitness,
    other_rows_hidden,
    projects_of,
)
from curation.cross_project_leak._library_actors import ACTOR_HEADER, PERSON, acting_as_actors
from curation.cross_project_leak._library_vehicle_rows import turn_plate_text_off
from curation.cross_project_leak._library_world import (
    LIBRARY_SLUG,
    LibraryWorld,
    library_rows,
    seed_library_world,
)
from curation.cross_project_leak._record_routes import FOREIGN_REFUSED, OWN_SERVES
from curation.cross_project_leak._route_bodies import route_bodies, route_params
from curation.cross_project_leak._route_tables import (
    CALENDAR_ALBUM_ROUTES,
    EXPECTED_5XX,
    LIBRARY_ACTORS,
    LIBRARY_NO_WRITE,
    LIBRARY_PATHS,
    LIBRARY_PERSON_ROUTES,
    LIBRARY_PLATES_OFF_LAST,
    LIBRARY_QUEUES_FIRST,
    LIBRARY_REFUSED,
    LIBRARY_REQUESTS,
    NO_WRITE,
    PG_ROW_IDS,
    POSTGRES_BACKED_PREFIXES,
    READ_IMAGE_FOR,
    READ_QUERIES,
    RECORD_CROP_FOR,
    SLUG_QUERIES,
    STREAMING_ROUTES,
    UNBOUND_BY_DESIGN,
    UNREACHED_OK,
    UNSEEDED_WRITES,
    UUID_JOB_ID,
    WRITES_FIRST,
    is_library_route,
)
from curation.cross_project_leak._row_witness import scoped_tables
from curation.cross_project_leak._seeders import NAME_FOR, PREPARE
from curation.cross_project_leak._store_scope import (
    added_outside_project,
    files_of_project,
    store_files,
)
from src.config.settings import TritonModelConfig
from src.config.video_engine import video_object_model
from src.db.repos import embedding_spaces as spaces_repo
from src.services.models import detector_catalogue
from src.services.models.model_control import ModelControlService
from tests.embedding_spaces._seed import shipped_engines


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator
    from pathlib import Path

    from curation.cross_project_leak._env_types import LeakEnv


pytestmark = pytest.mark.db


def _is_library(key: tuple[str, str]) -> bool:
    """A library route (``{L}``): swept against the library world, refused by a workspace."""
    return is_library_route(key[1])


def _refused_as_workspace(response: Any, tag: str) -> list[str]:
    """A workspace project must answer a library route ``409 project_not_library``."""
    body = (
        response.json()
        if response.headers.get('content-type', '').startswith('application/json')
        else {}
    )
    detail = body.get('detail') if isinstance(body, dict) else None
    code = detail.get('error') if isinstance(detail, dict) else None
    if response.status_code == 409 and code == 'project_not_library':
        return []
    return [
        f'{tag}: a workspace answered {response.status_code} {response.text[:200]}, not 409 project_not_library'
    ]


def _served_urls(value: Any) -> list[str]:
    """Every string in a JSON body that *is* a curation URL."""
    if isinstance(value, str):
        return [value] if value.startswith(f'{API}/') else []
    if isinstance(value, dict):
        return [u for v in value.values() for u in _served_urls(v)]
    if isinstance(value, list):
        return [u for v in value for u in _served_urls(v)]
    return []


def _scoped_routes(app: Any) -> list[tuple[str, str]]:
    """Every (method, path template) mounted under the scoped prefix."""
    out: list[tuple[str, str]] = []
    for route in api_routes(app):
        path = route.path
        if not path.startswith(SCOPED) or path[len(SCOPED) :].startswith(POSTGRES_BACKED_PREFIXES):
            continue
        out.extend((method, path) for method in sorted(route.methods or ()) if method != 'HEAD')
    return out


def _fill(
    path: str,
    slug: str,
    key: tuple[str, str] | None = None,
    pg_ids: dict[str, str] | None = None,
) -> str:
    params = route_params(slug)
    for param, row in PG_ROW_IDS.get(key, {}).items():
        params[param] = (pg_ids or {})[row]
    if key in RECORD_CROP_FOR:
        params['crop_id'] = crop_wire_id(slug, RECORD_CROP_FOR[key])
    if key in READ_IMAGE_FOR:
        params['image_id'] = image_id(slug, READ_IMAGE_FOR[key])
    if key in NAME_FOR:
        params['name'] = NAME_FOR[key]
    if key in UUID_JOB_ID:
        params['job_id'] = route_params(slug)['partition_id']

    def _sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name == 'project':
            return slug
        if name not in params:
            raise AssertionError(f'unmapped route {path}: add {name!r} to route_params')
        return params[name]

    return re.sub(r'\{(\w+)(?::\w+)?\}', _sub, path)


def _is_streaming(app: Any, path: str) -> bool:
    for route in api_routes(app):
        if route.path == path:
            annotation = inspect.signature(route.endpoint).return_annotation
            return 'StreamingResponse' in str(annotation)
    return False


def _markers(slug: str) -> tuple[str, ...]:
    return (
        # `_stored_prompt_pack`/
        # `_stored_region_profile` already name every seeded pack/profile
        # `f'{slug}-model'` -- but nothing scanned responses for that
        # pattern, so a config-store *content* leak (another project's
        # cached pack/profile showing up in a list response) was invisible
        # to this sweep even though the marker was right there in the doc
        # id/name the whole time.
        *(
            f'{slug}{kind}'
            for kind in ('-item', '-img', '-label', '-job', '-fp', '-campaign', '-model')
        ),
        CLASS_NAMES[slug],
        # the wire ids of the record rows carry no slug, so each id is a marker of its own
        *(crop_wire_id(slug, n) for n in (*RECORD_ITEMS, *WRITE_ITEMS)),
        *(image_id(slug, n) for n in RECORD_IMAGES),
    )


def _written_tree(env: LeakEnv, slug: str) -> dict[str, str]:
    """What a route may have written under the sweep's root: everything but the derived-file store,
    which holds the engine's cache of cuts a read made (the cut is not a write of the project;
    where a cut lands is checked in :func:`_sweep` against the bound project's key), and the
    project's exports, which live in that store and are its data."""
    dirs = [p for p in env.root.iterdir() if p.name != 'store']
    return _dir_digest([*dirs, env.records[slug].resources.export_root])


_SETTLED_NS = 2_000_000_000
_HASHED: dict[tuple[str, int, int, int], str] = {}


def _file_digest(path: Path) -> str:
    """The content hash of a file, read again only when its stat (inode, size, mtime) changed: a rewrite
    of the same bytes still hashes the same, a change of bytes always moves the mtime or the size."""
    st = path.stat()
    key = (str(path), st.st_ino, st.st_size, st.st_mtime_ns)
    if key in _HASHED:
        return _HASHED[key]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    # a file written inside the clock's granularity could be rewritten with the same size and the same
    # stamp: only a settled file is remembered
    if time.time_ns() - st.st_mtime_ns > _SETTLED_NS:
        _HASHED[key] = digest
    return digest


def _dir_digest(dirs: list[Path]) -> dict[str, str]:
    digest: dict[str, str] = {}
    for root in dirs:
        if root.is_file():
            digest[str(root)] = _file_digest(root)
            continue
        if not root.exists():
            continue
        for path in sorted(root.rglob('*')):
            if path.is_file():
                digest[str(path)] = _file_digest(path)
    return digest


@dataclass
class SweepResult:
    """What one pass as one project found and covered."""

    leaks: list[str] = field(default_factory=list)
    wrote: set[tuple[str, str]] = field(default_factory=set)
    statuses: dict[tuple[str, str], int] = field(default_factory=dict)
    exercised: int = 0
    write_routes: int = 0


def _sweep(env: LeakEnv, slug: str, foreign: ForeignWitness) -> SweepResult:
    """Call every scoped route as ``slug``: its leaks, the routes that wrote, the status each
    answered and how many routes were exercised."""
    app, records = env.app, env.records
    project_key = records[slug].lock_key
    assert project_key is not None, f'{slug} has no lock_key'
    # An event names its project by the bound record's row id (a record without one by slug).
    own_event_targets = {slug, str(records[slug].id)}
    foreign_markers = [m for other in SLUGS if other != slug for m in _markers(other)]
    bodies = route_bodies(slug)

    result = SweepResult()
    leaks = result.leaks
    client = TestClient(app, raise_server_exceptions=False)
    # Reads first, against the seeded state; then the writes that need it whole, then every other write.
    ordered = sorted(
        _scoped_routes(app),
        key=lambda route: (
            route[0] != 'GET',
            (route[0], route[1][len(SCOPED) :]) not in WRITES_FIRST,
        ),
    )
    for method, template in ordered:
        if template in STREAMING_ROUTES:
            continue
        key = (method, template[len(SCOPED) :])
        url = _fill(template, slug, key, env.pg_ids.get(slug))
        if _is_library(key):
            ask: dict[str, Any] = {} if method in ('GET', 'DELETE') else {'json': {}}
            refused = client.request(method, url, **ask)
            leaks.extend(_refused_as_workspace(refused, f'[{slug}] {method} {key[1]}'))
            continue
        before_events = len(env.events)
        if key in PREPARE:
            PREPARE[key](env, slug)
        tree_before = _written_tree(env, slug) if method != 'GET' else {}
        if method != 'GET':
            foreign.settle()
        store_before = store_files(env.root / 'store')
        kwargs: dict[str, Any] | None = bodies.get(key) or READ_QUERIES.get(key)
        if key in SLUG_QUERIES:
            kwargs = SLUG_QUERIES[key](slug)
        if kwargs is None:
            kwargs = {} if method in ('GET', 'DELETE') else {'json': {}}
        response = client.request(method, url, **kwargs)
        result.exercised += 1
        route_events = env.events[before_events:]
        leaks.extend(
            f'[{slug}] {method} {key[1]}: added {path} to the store, outside projects/{project_key}/'
            for path in added_outside_project(
                store_before, store_files(env.root / 'store'), project_key
            )
        )
        tag = f'[{slug}] {method} {key[1]}'
        leaks.extend(
            f'{tag}: event {event.get("type")} went to project {event.get("project")!r}'
            for event in route_events
            if event.get('project') not in own_event_targets and key not in UNBOUND_BY_DESIGN
        )

        body = response.text
        leaks.extend(foreign.scan(response, tag))
        leaks.extend(f'{tag}: response carries {m!r}' for m in foreign_markers if m in body)
        if response.headers.get('content-type', '').startswith('application/json'):
            leaks.extend(
                f'{tag}: served URL {u!r} is not under {slug} prefix'
                for u in _served_urls(response.json())
                if u != f'{API}/projects/{slug}' and not u.startswith(f'{API}/projects/{slug}/')
            )
        if response.status_code >= 500 and key not in EXPECTED_5XX:
            leaks.append(f'{tag}: unexpected {response.status_code} {body[:300]}')
        result.statuses[key] = response.status_code
        if key in OWN_SERVES and not OWN_SERVES[key](response, slug):
            leaks.append(
                f"{tag}: does not serve the bound project's own seeded row "
                f'({response.status_code} {body[:200]}): the seed is broken, or the route no '
                'longer reads the record, so this sweep would pass without proving anything'
            )
        if (key in READ_QUERIES or key in SLUG_QUERIES) and response.status_code == 422:
            leaks.append(f'{tag}: unmapped query (422 {body[:200]})')
        if method != 'GET':
            result.write_routes += 1
            if response.status_code == 422 and key not in NO_WRITE:
                leaks.append(f'{tag}: unmapped body (422 {body[:200]})')
            foreign_leaks, own_rows_changed = foreign.after_write(tag)
            leaks.extend(foreign_leaks)
            # A write changes a row of the bound project or a file it created or changed
            # (another project's dirs are checked apart).
            if _written_tree(env, slug) != tree_before or own_rows_changed:
                result.wrote.add(key)
            elif key not in NO_WRITE and key not in UNSEEDED_WRITES:
                leaks.append(
                    f'{tag}: mutating route wrote nothing ({response.status_code} {body[:200]})'
                )
    return result


def _read_kwargs(key: tuple[str, str], slug: str) -> dict[str, Any]:
    """The query a read of ``key`` carries as ``slug`` (the sweep tables, as ``_sweep`` reads them)."""
    if key in SLUG_QUERIES:
        return SLUG_QUERIES[key](slug)
    return READ_QUERIES.get(key, {})


def _foreign_ids_refused(env: LeakEnv, owner: str, asker: str) -> list[str]:
    """``asker`` is bound and names well-formed ids of rows ``owner`` holds in the record: every
    route that reads the record answers a not-found, never the row. The same request as ``owner``
    must serve the row first, so a missing or deleted row cannot make the refusal vacuous."""
    client = TestClient(env.app, raise_server_exceptions=False)
    out: list[str] = []
    for key, refused in FOREIGN_REFUSED.items():
        own_url = _fill(f'{SCOPED}{key[1]}', owner, key)
        kwargs = _read_kwargs(key, owner)
        own = client.get(own_url, **kwargs)
        if not OWN_SERVES[key](own, owner):
            out.append(
                f'[{owner}] GET {key[1]}: does not serve its own row ({own.status_code} '
                f'{own.text[:200]}), so the refusal of {asker} proves nothing'
            )
        foreign = client.get(
            own_url.replace(f'/projects/{owner}/', f'/projects/{asker}/', 1), **kwargs
        )
        if not refused(foreign):
            out.append(
                f"[{asker}] GET {key[1]}: a well-formed id of {owner}'s row was not refused "
                f'({foreign.status_code} {foreign.text[:200]})'
            )
    return out


def _unreached(
    statuses: dict[tuple[str, str], int], wrote: set[tuple[str, str]], slug: str
) -> list[str]:
    """Coverage ratchet: a route that answered 4xx/5xx, wrote nothing and has no reasoned excuse
    never got past validation or a missing id, so the sweep proved nothing about it."""
    excused = set(NO_WRITE) | set(UNSEEDED_WRITES) | set(UNREACHED_OK) | set(EXPECTED_5XX)
    out = [
        f'[{slug}] {m} {p}: answered {code} and is not excused (give it valid params/ids in '
        'the sweep tables, or list it in UNREACHED_OK with a reason)'
        for (m, p), code in sorted(statuses.items())
        if code >= 400 and (m, p) not in excused and (m, p) not in wrote
    ]
    out.extend(
        f'[{slug}] {m} {p}: listed in UNREACHED_OK but answered {code}; drop the entry'
        for (m, p), code in sorted(statuses.items())
        if code < 400 and (m, p) in UNREACHED_OK
    )
    return out


# Every route twice, a digest of each table a write route touched: the timeout leaves room for a loaded host.
@pytest.mark.timeout(1500)
@pytest.mark.parametrize(('first', 'second'), [('alpha', 'beta'), ('beta', 'alpha')])
@pytest.mark.usefixtures('library_world')
def test_every_scoped_route_stays_inside_the_bound_project(
    leak_env: LeakEnv, first: str, second: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def item_space(_target: object) -> object:  # the sweep has no embedding-space rows
        return type('Space', (), {'vector_field': 'pe_embedding'})()

    monkeypatch.setattr('src.routers.curation.cluster_partitions.embedding_space', item_space)
    app = leak_env.app
    routes = _scoped_routes(app)
    assert len(routes) > 100, f'expected the full scoped surface, got {len(routes)} routes'
    streaming_unmapped = sorted({p for _m, p in routes if _is_streaming(app, p)} - STREAMING_ROUTES)
    assert not streaming_unmapped, f'unmapped streaming route(s): {streaming_unmapped}'
    mutating = {
        (m, p[len(SCOPED) :])
        for m, p in routes
        if m != 'GET' and not _is_library((m, p[len(SCOPED) :]))
    }
    every = {(m, p[len(SCOPED) :]) for m, p in routes}
    mapped = set(NO_WRITE) | set(route_bodies('x'))
    stale = sorted(
        (mapped - mutating)
        | (set(UNSEEDED_WRITES) - every)
        | (set(READ_QUERIES) - every)
        | (set(SLUG_QUERIES) - every)
        | (set(PG_ROW_IDS) - every)
        | (set(RECORD_CROP_FOR) - every)
        | (set(OWN_SERVES) - every)
        | (set(FOREIGN_REFUSED) - every)
        | (set(READ_IMAGE_FOR) - every)
        | (set(UNREACHED_OK) - every)
        | (set(PREPARE) - every)
        | (set(WRITES_FIRST) - every)
    )
    assert not stale, f'entries for routes that no longer exist: {stale}'

    expected = sum(
        1 for m, p in routes if p not in STREAMING_ROUTES and not _is_library((m, p[len(SCOPED) :]))
    )
    pass_first, foreign_first = _pass(leak_env, first)
    first_dirs = _dir_digest(leak_env.own_dirs[first])
    first_key = leak_env.records[first].lock_key
    assert first_key is not None
    store = leak_env.root / 'store'
    first_store = files_of_project(store, first_key)
    assert first_store, (
        f"the first pass cut no file under {first}'s key: the erase check would be vacuous"
    )
    pass_second, foreign_second = _pass(leak_env, second)
    changed = sorted(
        path
        for path, digest in _dir_digest(leak_env.own_dirs[first]).items()
        if first_dirs.get(path) != digest
    ) + sorted(set(first_dirs) - set(_dir_digest(leak_env.own_dirs[first])))

    leaks = pass_first.leaks + pass_second.leaks
    leaks.extend(_foreign_ids_refused(leak_env, first, second))
    leaks.extend(_foreign_ids_refused(leak_env, second, first))
    leaks.extend(_unreached(pass_first.statuses, pass_first.wrote, first))
    leaks.extend(_unreached(pass_second.statuses, pass_second.wrote, second))
    leaks.extend(f"[{second}] changed {first}'s file {p}" for p in changed)
    leaks.extend(
        f"[{second}] removed {first}'s derived file {p}"
        for p in sorted(first_store - files_of_project(store, first_key))
    )
    assert not leaks, 'cross-project leak(s):\n' + '\n'.join(sorted(set(leaks)))
    # Not vacuous: every route was called, every other project's rows were compared after every
    # write, and every mutating route not excused in NO_WRITE really wrote.
    for done, foreign in ((pass_first, foreign_first), (pass_second, foreign_second)):
        assert done.exercised == expected, f'exercised {done.exercised} of {expected} routes'
        assert done.write_routes == len(mutating), (
            f'{done.write_routes} write routes of {len(mutating)}'
        )
        foreign.assert_checked(routes=expected, write_routes=len(mutating))
    expected_writers = mutating - set(NO_WRITE) - set(UNSEEDED_WRITES)
    wrote = pass_second.wrote
    assert expected_writers <= wrote, f'routes that never wrote: {sorted(expected_writers - wrote)}'
    stale_excuses = sorted(set(NO_WRITE) & wrote)
    assert not stale_excuses, f'these routes do write; drop them from NO_WRITE: {stale_excuses}'


def test_row_level_security_hides_every_foreign_row(
    leak_env: LeakEnv, library_world: LibraryWorld
) -> None:
    """(c) For every project-scoped table the catalogue lists, and every ordered pair of the world's
    projects (default, alpha, beta, the library): the application role, under the first project's
    scope, reads none of the second's rows. Most pairs hold rows to hide (a count of checks that
    had none fails the test, so an empty world cannot pass)."""
    projects = projects_of(leak_env.pg_conninfo)
    assert set(projects.values()) == {*SLUGS, LIBRARY_SLUG}, projects
    tables = scoped_tables(leak_env.pg_conninfo)
    assert len(tables) > 40, f'the catalog lists {len(tables)} project-scoped tables'
    leaks, checks, armed = other_rows_hidden(
        leak_env.pg_conninfo, leak_env.pg_app_conninfo, tables, projects
    )
    assert not leaks, 'row-level security leak(s):\n' + '\n'.join(leaks)
    assert checks == len(tables) * len(projects) * (len(projects) - 1)
    assert armed > checks // 4, f'only {armed} of {checks} checks had foreign rows to hide'


def _pass(leak_env: LeakEnv, slug: str) -> tuple[SweepResult, ForeignWitness]:
    """One sweep as ``slug``, with the other projects' ids and rows watched."""
    foreign = ForeignWitness.open(leak_env.pg_conninfo, leak_env.pg_app_conninfo, slug)
    return _sweep(leak_env, slug, foreign), foreign


@pytest.fixture
def library_world(leak_env: LeakEnv) -> LibraryWorld:
    return seed_library_world(leak_env.pg_conninfo)


@pytest.fixture
def public_address(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The world's deployment has a public https address, which the owner's link routes make addresses at."""
    from src.config.accounts import account_settings

    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.sweep.example.test')
    account_settings.cache_clear()
    yield
    account_settings.cache_clear()


@pytest.fixture
def library_actors(leak_env: LeakEnv) -> Iterator[None]:
    """The library routes' callers (a phone's key, a session with the locked folder open) for the test."""
    with acting_as_actors(leak_env.app):
        yield


def _json_documents(response: Any) -> Any:
    """The body as JSON; a line stream (``application/jsonl``) as the list of its lines."""
    if response.headers['content-type'].startswith('application/jsonl'):
        return [json.loads(line) for line in response.text.splitlines() if line.strip()]
    return response.json()


def _error_code(response: Any) -> str | None:
    """The ``error`` of a served refusal (``{"detail": {"error": ...}}``), the sentence of one that answers a
    plain ``detail`` string, else ``None``."""
    try:
        detail = response.json().get('detail')
    except ValueError:
        return None
    if isinstance(detail, str):
        return detail
    return detail.get('error') if isinstance(detail, dict) else None


def _library_url(template: str, params: dict[str, str]) -> str:
    def _sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if name == 'project':
            return LIBRARY_SLUG
        if name not in params:
            raise AssertionError(
                f'unmapped library route {template}: add {name!r} to LibraryWorld.params'
            )
        return params[name]

    return re.sub(r'\{(\w+)(?::\w+)?\}', _sub, template)


def _library_request(client: TestClient, method: str, template: str, world: LibraryWorld) -> Any:
    key = (method, template[len(SCOPED) :])
    params = world.params()
    if key in CALENDAR_ALBUM_ROUTES:
        params = {**params, 'smart_album_id': params['calendar_album_id']}
    make = LIBRARY_REQUESTS.get(key)
    kwargs = make(params) if make is not None else {}
    if not kwargs and method not in ('GET', 'DELETE'):
        kwargs = {'json': {}}
    # the body names the world's values by their own names; the path may take another one (LIBRARY_PATHS)
    params = {**params, **{name: params[of] for name, of in LIBRARY_PATHS.get(key, {}).items()}}
    if key in LIBRARY_ACTORS:
        kwargs = {**kwargs, 'headers': {ACTOR_HEADER: LIBRARY_ACTORS[key]}}
    if key in LIBRARY_PERSON_ROUTES:
        kwargs = {**kwargs, 'headers': {ACTOR_HEADER: f'{PERSON}{world.owner_user_key}'}}
    return client.request(method, _library_url(template, params), **kwargs)


def _cancel_queued(conninfo: str, project: uuid.UUID, kind: str) -> None:
    """The queued jobs of ``kind`` end ``cancelled``, the statement of ``repo.cancel`` for a queued job."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute(
            "UPDATE jobs SET cancel_requested_at = now(), cancel_requested_by = 'sweep', status = 'cancelled', "
            "finished_at = now(), updated_at = now() WHERE project_id = %s AND kind = %s AND status = 'queued'",
            (project, kind),
        )


@pytest.mark.usefixtures('library_actors', 'public_address')
def test_every_library_route_stays_inside_the_library(
    leak_env: LeakEnv, library_world: LibraryWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ``{L}`` route answers the library world from the library alone: no workspace marker or
    URL in its answer, no 5xx, no 4xx (a valid request for every route), and a mutating route writes
    the library's rows and no other project's."""
    from _content_fake import FrontCalls

    from src.routers.curation import phone as phone_router
    from src.services import engine_inference
    from src.services.projects.registry import get_project_registry

    async def no_face_found(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            'status': 'success',
            'num_faces': 0,
            'faces': [],
            'embeddings': [],
            'orig_shape': (200, 300),
        }

    # no engine and no front run here: a drawn box finds no face (the face is kept without a vector), and the
    # phone's verify asks a front only for a copy whose bytes match
    monkeypatch.setattr(engine_inference, 'detect_faces', no_face_found)

    async def every_model_ready(_self: object) -> list[dict[str, str]]:
        names = [*shipped_engines(), video_object_model(), TritonModelConfig.YOLO_MODEL]
        return [{'name': n, 'version': '1', 'state': 'READY'} for n in names]

    # the model server is dead in this sweep; choosing the library's encoder asks it which models are built and loaded
    monkeypatch.setattr(ModelControlService, 'get_repository_index', every_model_ready)
    # the space registry reads the installed-engine inventory (model_engines rows), which this world never built
    monkeypatch.setattr(spaces_repo, 'ready_engine_contracts', lambda _session: shipped_engines())
    monkeypatch.setattr(phone_router, 'get_photo_path_client', FrontCalls)

    async def detector_installed(_name: str) -> object:
        return SimpleNamespace(input_size=640)

    # no model repository runs here: the detector catalogue reads each candidate's manifest and class names
    monkeypatch.setattr(detector_catalogue, 'head_of', detector_installed)
    monkeypatch.setattr(detector_catalogue, 'get_class_names', lambda _name: {0: 'car'})
    record = get_project_registry().snapshot()[LIBRARY_SLUG]
    assert record.kind == 'library'
    conninfo = leak_env.pg_conninfo
    assert library_rows(conninfo, library_world.project)[0] > 0, 'the library world has no photos'
    routes = [(m, p) for m, p in _scoped_routes(leak_env.app) if _is_library((m, p[len(SCOPED) :]))]
    keys = {(m, p[len(SCOPED) :]) for m, p in routes}
    stale = sorted(
        (
            set(LIBRARY_REQUESTS)
            | set(LIBRARY_NO_WRITE)
            | set(LIBRARY_ACTORS)
            | set(LIBRARY_PERSON_ROUTES)
            | set(LIBRARY_PLATES_OFF_LAST)
            | set(LIBRARY_PATHS)
            | set(LIBRARY_REFUSED)
            | CALENDAR_ALBUM_ROUTES
        )
        - keys
    )
    assert not stale, f'library entries for routes that no longer exist: {stale}'
    workspace_markers = [m for slug in SLUGS for m in _markers(slug)]
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    foreign = ForeignWitness.open(conninfo, leak_env.pg_app_conninfo, LIBRARY_SLUG)
    leaks: list[str] = []
    writes = 0
    # Reads first, then the writes that queue a job another write would hold the group of; deletes last, so
    # every route that acts on a row (a stack's pick, its keep-top) runs before the delete that breaks it.
    first = {(m, SCOPED + t) for m, t in LIBRARY_QUEUES_FIRST}
    last = {(m, SCOPED + t) for m, t in LIBRARY_PLATES_OFF_LAST}
    for method, template in sorted(
        routes,
        key=lambda r: (r[0] != 'GET', r not in first, r in last, r[0] == 'DELETE', r[1]),
    ):
        key = (method, template[len(SCOPED) :])
        if key in LIBRARY_PLATES_OFF_LAST:
            turn_plate_text_off(library_world.project)
        tag = f'[{LIBRARY_SLUG}] {method} {key[1]}'
        before = library_rows(conninfo, library_world.project)
        if method != 'GET':
            foreign.settle()
        response = _library_request(client, method, template, library_world)
        leaks.extend(foreign.scan(response, tag))
        leaks.extend(
            f'{tag}: response carries {m!r}' for m in workspace_markers if m in response.text
        )
        if response.headers.get('content-type', '').startswith('application/json'):
            prefix = f'{API}/projects/{LIBRARY_SLUG}/'
            leaks.extend(
                f'{tag}: served URL {u!r} is not under {LIBRARY_SLUG}'
                for u in _served_urls(_json_documents(response))
                if not u.startswith(prefix)
            )
        refused = LIBRARY_REFUSED.get(key)
        if refused is not None:
            code = _error_code(response)
            if (response.status_code, code) != refused[:2]:
                leaks.append(
                    f'{tag}: answered {response.status_code} {response.text[:200]}, not the refusal '
                    f'{refused[0]} {refused[1]} the world is excused with'
                )
        elif response.status_code >= 400:
            leaks.append(f'{tag}: answered {response.status_code} {response.text[:500]}')
        if method == 'GET':
            continue
        if key in LIBRARY_QUEUES_FIRST:
            _cancel_queued(conninfo, library_world.project, LIBRARY_QUEUES_FIRST[key])
        writes += 1
        foreign_leaks, own_rows_changed = foreign.after_write(tag)
        leaks.extend(foreign_leaks)
        wrote = library_rows(conninfo, library_world.project) != before or own_rows_changed
        if not wrote and key not in LIBRARY_NO_WRITE and key not in LIBRARY_REFUSED:
            leaks.append(f'{tag}: mutating library route wrote nothing')
    assert not leaks, 'library route leak(s):\n' + '\n'.join(sorted(set(leaks)))
    assert writes > 0, 'the library has no write route in the sweep'
    foreign.assert_checked(routes=len(routes), write_routes=writes)
