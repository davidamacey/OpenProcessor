"""The isolation proof (projects_plan.md §10 P1): every scoped curation
route, swept first as one project and then as the other (alpha then beta,
and beta then alpha), reads and writes only the bound project's
OpenSearch indexes, directories, caches and event stream.

Why two passes: a process cache primed by the first project is read back
by the second one. A single sweep as one project can never see that.

Setup: three ordinary projects -- ``default``, ``alpha`` and ``beta`` --
on a fake OpenSearch transport behind the real
project guard. Each is seeded with its own items, images, labels and
classes, and with filesystem state under its own resources (job state,
a training run, an FP centroid store). Every id and class name embeds
the project slug, so a leak is greppable.

Per route, both passes assert:
- no OpenSearch access to another project's index (recorded *above* the
  guard with this file's own parser, so a refused or swallowed access
  still counts, and ``mget``/``msearch``/``bulk`` bodies are read whatever
  their Python type);
- the bound project never drifts;
- no other project's marker in the response, and every served URL is
  under the bound project's prefix;
- no event reaching another project's stream, and no event on the
  global stream;
- no 5xx unless listed in ``EXPECTED_5XX`` with a reason;
- a mutating route sends a valid body (a 422 means "unmapped body") and
  really writes (to the bound project's indexes or dirs) unless listed in
  ``NO_WRITE`` with a reason.
- every file a request adds to the derived-file store lies under the bound
  project's key (``projects/<key>/``); a read may cut a file, never under
  another project's key.
Across the second pass, the first project's directories are byte-for-byte
unchanged, and so is the listing of its derived files in the store (a route of
the second project that erases them is a leak).

Routes are enumerated from the app's route table, so a route added later
is covered automatically; a new path parameter, streaming route or
mutating route fails the test until it is mapped below.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import re
from typing import TYPE_CHECKING, Any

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
from curation.cross_project_leak._library_world import (
    LIBRARY_SLUG,
    LibraryWorld,
    library_rows,
    seed_library_world,
)
from curation.cross_project_leak._pg_rows import record_rows
from curation.cross_project_leak._record_routes import FOREIGN_REFUSED, OWN_SERVES
from curation.cross_project_leak._route_bodies import route_bodies, route_params
from curation.cross_project_leak._route_tables import (
    EXPECTED_5XX,
    LIBRARY_NO_WRITE,
    LIBRARY_PREFIX,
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
)
from curation.cross_project_leak._seeded_files import fake_index
from curation.cross_project_leak._seeders import NAME_FOR, PREPARE
from curation.cross_project_leak._store_scope import (
    added_outside_project,
    files_of_project,
    store_files,
)


if TYPE_CHECKING:
    from pathlib import Path

    from curation.cross_project_leak._transport import LeakEnv


pytestmark = pytest.mark.db


def _is_library(key: tuple[str, str]) -> bool:
    """A library route (``{L}``): swept against the library world, refused by a workspace."""
    return key[1] == LIBRARY_PREFIX.rstrip('/') or key[1].startswith(LIBRARY_PREFIX)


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


def _dir_digest(dirs: list[Path]) -> dict[str, str]:
    digest: dict[str, str] = {}
    for root in dirs:
        if root.is_file():
            digest[str(root)] = hashlib.sha256(root.read_bytes()).hexdigest()
            continue
        if not root.exists():
            continue
        for path in sorted(root.rglob('*')):
            if path.is_file():
                digest[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


Shape = tuple[str, str, str]  # (index role, HTTP verb, OpenSearch action)


def _shape(role_of: dict[str, str], verb: str, os_url: str, index: str) -> Shape:
    parts = [p for p in os_url.split('?', 1)[0].split('/') if p]
    action = next((p for p in parts if p.startswith('_')), '<index>')
    return role_of.get(index, 'foreign'), verb, action


def _sweep(
    env: LeakEnv, slug: str, only: Any = None
) -> tuple[
    list[str],
    set[tuple[str, str]],
    dict[tuple[str, str], collections.Counter[Shape]],
    dict[tuple[str, str], int],
]:
    """Call every scoped route (or those ``only`` accepts) as ``slug``.
    Returns (leaks, routes that wrote, the OpenSearch request shapes each
    route issued, counted per index role, the status each route answered)."""
    app, records = env.app, env.records
    own_indexes = {fake_index(slug, role) for role in ('images', 'items')}
    project_key = records[slug].lock_key
    assert project_key is not None, f'{slug} has no lock_key'
    # An event names its project by the bound record's row id (a record without one by slug).
    own_event_targets = {slug, str(records[slug].id)}
    foreign_indexes = {
        name: other
        for other, record in records.items()
        if other != slug
        for name in (fake_index(other, 'images'), fake_index(other, 'items'))
    }
    foreign_markers = [m for other in SLUGS if other != slug for m in _markers(other)]
    bodies = route_bodies(slug)

    role_of = {fake_index(slug, role): role for role in ('images', 'items')}
    leaks: list[str] = []
    wrote: set[tuple[str, str]] = set()
    roles: dict[tuple[str, str], collections.Counter[Shape]] = {}
    statuses: dict[tuple[str, str], int] = {}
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
        if only is not None and not only(key):
            continue
        url = _fill(template, slug, key, env.pg_ids.get(slug))
        if _is_library(key):
            ask: dict[str, Any] = {} if method in ('GET', 'DELETE') else {'json': {}}
            refused = client.request(method, url, **ask)
            leaks.extend(_refused_as_workspace(refused, f'[{slug}] {method} {key[1]}'))
            continue
        before_access, before_write, before_events = (
            len(env.accesses),
            len(env.transport.writes),
            len(env.events),
        )
        if key in PREPARE:
            PREPARE[key](env, slug)
        tree_before = _written_tree(env, slug) if method != 'GET' else {}
        rows_before = record_rows(env.pg_conninfo) if method != 'GET' else {}
        store_before = store_files(env.root / 'store')
        kwargs: dict[str, Any] | None = bodies.get(key) or READ_QUERIES.get(key)
        if key in SLUG_QUERIES:
            kwargs = SLUG_QUERIES[key](slug)
        if kwargs is None:
            kwargs = {} if method in ('GET', 'DELETE') else {'json': {}}
        response = client.request(method, url, **kwargs)
        route_accesses = env.accesses[before_access:]
        route_writes = env.transport.writes[before_write:]
        route_events = env.events[before_events:]
        leaks.extend(
            f'[{slug}] {method} {key[1]}: added {path} to the store, outside projects/{project_key}/'
            for path in added_outside_project(
                store_before, store_files(env.root / 'store'), project_key
            )
        )
        tag = f'[{slug}] {method} {key[1]}'
        roles[key] = collections.Counter(
            shape
            for _b, verb, os_url, index in route_accesses
            if (shape := _shape(role_of, verb, os_url, index))[0] != 'registry'
        )

        for bound, _verb, os_url, index in route_accesses:
            if index == '*' or index in foreign_indexes:
                leaks.append(
                    f'{tag}: bound={bound} reached {foreign_indexes.get(index, "every")!r} '
                    f'index {index} ({os_url})'
                )
            if bound != slug and key not in UNBOUND_BY_DESIGN:
                leaks.append(f'{tag}: OpenSearch call bound to {bound!r}')
        leaks.extend(
            f'{tag}: event {event.get("type")} went to project {event.get("project")!r}'
            for event in route_events
            if event.get('project') not in own_event_targets and key not in UNBOUND_BY_DESIGN
        )

        body = response.text
        leaks.extend(f'{tag}: response carries {m!r}' for m in foreign_markers if m in body)
        if response.headers.get('content-type', '').startswith('application/json'):
            leaks.extend(
                f'{tag}: served URL {u!r} is not under {slug} prefix'
                for u in _served_urls(response.json())
                if u != f'{API}/projects/{slug}' and not u.startswith(f'{API}/projects/{slug}/')
            )
        if response.status_code >= 500 and key not in EXPECTED_5XX:
            leaks.append(f'{tag}: unexpected {response.status_code} {body[:300]}')
        statuses[key] = response.status_code
        if key in OWN_SERVES and not OWN_SERVES[key](response, slug):
            leaks.append(
                f"{tag}: does not serve the bound project's own seeded row "
                f'({response.status_code} {body[:200]}): the seed is broken, or the route no '
                'longer reads the record, so this sweep would pass without proving anything'
            )
        if (key in READ_QUERIES or key in SLUG_QUERIES) and response.status_code == 422:
            leaks.append(f'{tag}: unmapped query (422 {body[:200]})')
        if method != 'GET':
            if response.status_code == 422 and key not in NO_WRITE:
                leaks.append(f'{tag}: unmapped body (422 {body[:200]})')
            # A write is an OpenSearch write to its own index or any file it
            # created/changed (another project's dirs are checked apart).
            rows_after = record_rows(env.pg_conninfo)
            leaks.extend(
                f'{tag}: the rows of project {project} changed: {rows_before.get(project)} -> {rows}'
                for project, rows in rows_after.items()
                if project != records[slug].id and rows != rows_before.get(project)
            )
            if (
                any(w in own_indexes for w in route_writes)
                or _written_tree(env, slug) != tree_before
                or rows_after.get(records[slug].id) != rows_before.get(records[slug].id)
            ):
                wrote.add(key)
            elif key not in NO_WRITE and key not in UNSEEDED_WRITES:
                leaks.append(
                    f'{tag}: mutating route wrote nothing ({response.status_code} {body[:200]})'
                )
    return leaks, wrote, roles, statuses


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


def _cache_parity(
    first: str,
    second: str,
    shapes_first: dict[tuple[str, str], collections.Counter[Shape]],
    shapes_second: dict[tuple[str, str], collections.Counter[Shape]],
) -> list[str]:
    """A process cache keyed without the project answers the second project
    from the first one's data, so the route skips (some of) its own
    queries. Each route is the first call of its kind for each project, so
    the same route must issue the same requests, per index role and
    OpenSearch action, as either project."""
    return [
        f'[{second}] {m} {p}: issued {sorted(shapes_second.get((m, p), {}).items())}, '
        f'but as {first} {sorted(shapes_first[(m, p)].items())} (unkeyed cache?)'
        for (m, p) in shapes_first
        if shapes_first[(m, p)] != shapes_second.get((m, p))
    ]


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


@pytest.mark.parametrize(('first', 'second'), [('alpha', 'beta'), ('beta', 'alpha')])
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

    leaks_first, _, roles_first, status_first = _sweep(leak_env, first)
    first_dirs = _dir_digest(leak_env.own_dirs[first])
    first_key = leak_env.records[first].lock_key
    assert first_key is not None
    store = leak_env.root / 'store'
    first_store = files_of_project(store, first_key)
    assert first_store, (
        f"the first pass cut no file under {first}'s key: the erase check would be vacuous"
    )
    leaks_second, wrote, roles_second, status_second = _sweep(leak_env, second)
    skipped = _cache_parity(first, second, roles_first, roles_second)
    changed = sorted(
        path
        for path, digest in _dir_digest(leak_env.own_dirs[first]).items()
        if first_dirs.get(path) != digest
    ) + sorted(set(first_dirs) - set(_dir_digest(leak_env.own_dirs[first])))

    leaks = leaks_first + leaks_second + skipped
    leaks.extend(_foreign_ids_refused(leak_env, first, second))
    leaks.extend(_foreign_ids_refused(leak_env, second, first))
    leaks.extend(_unreached(status_first, wrote, first))
    leaks.extend(_unreached(status_second, wrote, second))
    leaks.extend(f"[{second}] changed {first}'s file {p}" for p in changed)
    leaks.extend(
        f"[{second}] removed {first}'s derived file {p}"
        for p in sorted(first_store - files_of_project(store, first_key))
    )
    assert not leaks, 'cross-project leak(s):\n' + '\n'.join(sorted(set(leaks)))
    # Not vacuous: every mutating route not excused in NO_WRITE really wrote.
    expected_writers = mutating - set(NO_WRITE) - set(UNSEEDED_WRITES)
    assert expected_writers <= wrote, f'routes that never wrote: {sorted(expected_writers - wrote)}'
    stale_excuses = sorted(set(NO_WRITE) & wrote)
    assert not stale_excuses, f'these routes do write; drop them from NO_WRITE: {stale_excuses}'


@pytest.fixture
def library_world(leak_env: LeakEnv) -> LibraryWorld:
    return seed_library_world(leak_env.pg_conninfo)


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
    make = LIBRARY_REQUESTS.get(key)
    kwargs = make(params) if make is not None else {}
    if not kwargs and method not in ('GET', 'DELETE'):
        kwargs = {'json': {}}
    return client.request(method, _library_url(template, params), **kwargs)


def test_every_library_route_stays_inside_the_library(
    leak_env: LeakEnv, library_world: LibraryWorld
) -> None:
    """Every ``{L}`` route answers the library world from the library alone: no workspace marker or
    URL in its answer, no 5xx, no 4xx (a valid request for every route), and a mutating route writes
    the library's rows and no other project's."""
    from src.services.projects.registry import get_project_registry

    record = get_project_registry().snapshot()[LIBRARY_SLUG]
    assert record.kind == 'library'
    conninfo = leak_env.pg_conninfo
    assert library_rows(conninfo, library_world.project)[0] > 0, 'the library world has no photos'
    routes = [(m, p) for m, p in _scoped_routes(leak_env.app) if _is_library((m, p[len(SCOPED) :]))]
    keys = {(m, p[len(SCOPED) :]) for m, p in routes}
    stale = sorted((set(LIBRARY_REQUESTS) | set(LIBRARY_NO_WRITE)) - keys)
    assert not stale, f'library entries for routes that no longer exist: {stale}'
    workspace_markers = [m for slug in SLUGS for m in _markers(slug)]
    client = TestClient(leak_env.app, raise_server_exceptions=False)
    leaks: list[str] = []
    for method, template in sorted(routes, key=lambda r: (r[0] != 'GET', r[1])):
        key = (method, template[len(SCOPED) :])
        tag = f'[{LIBRARY_SLUG}] {method} {key[1]}'
        before = record_rows(conninfo), library_rows(conninfo, library_world.project)
        response = _library_request(client, method, template, library_world)
        leaks.extend(
            f'{tag}: response carries {m!r}' for m in workspace_markers if m in response.text
        )
        if response.headers.get('content-type', '').startswith('application/json'):
            prefix = f'{API}/projects/{LIBRARY_SLUG}/'
            leaks.extend(
                f'{tag}: served URL {u!r} is not under {LIBRARY_SLUG}'
                for u in _served_urls(response.json())
                if not u.startswith(prefix)
            )
        if response.status_code >= 400:
            leaks.append(f'{tag}: answered {response.status_code} {response.text[:200]}')
        if method == 'GET':
            continue
        rows_after = record_rows(conninfo)
        leaks.extend(
            f'{tag}: the rows of project {project} changed'
            for project, rows in rows_after.items()
            if project != library_world.project and rows != before[0].get(project)
        )
        if (
            library_rows(conninfo, library_world.project) == before[1]
            and key not in LIBRARY_NO_WRITE
        ):
            leaks.append(f'{tag}: mutating library route wrote nothing')
    assert not leaks, 'library route leak(s):\n' + '\n'.join(sorted(set(leaks)))
