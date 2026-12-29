"""Every route of the app as an address a real deployment can open, ids read from its own API.

The route sweep, the live axe check and the audit scripts in `--live` mode all visit "the whole app".
For a route with an id in it (`/library/albums/[albumId]`) the id has to be one that exists, so
this module reads it from the same list route the screen reads (`GET .../library/albums`, `/people`,
`/tracks`, `/smart_albums`, `/memories`, `/stacks`, `/prints`, `/vehicles`, the first month of
`/timeline/photos`, and the config-store lists). Nothing is made up and nothing is written: every call is a GET.

The routes themselves come from the `+page.svelte` files under `src/routes`, so a page added to the
app is in the sweep without a list to keep. A route whose id cannot be read is returned with
`path=None` and a reason; `required` says whether that is a failure (a library screen of a loaded
library, a combine job: the acceptance run makes one) or only a note (an id that exists only after a user act).

Scopes: `/p/[project]/library/...` opens on a `kind: library` project, every other
`/p/[project]/...` on a `kind: workspace` project. The project is the one named by
`OP_CROPWRIGHT_LIVE_LIBRARY_PROJECT` / `OP_CROPWRIGHT_LIVE_PROJECT`, else the first served project of
that kind (the reserved `core` library only when no other library exists). A library screen whose list
is empty in that project is read from the other library projects the deployment serves, in the same
order, before it counts as having no id; a project named by the environment is the only one read.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fixtures import live_auth
from fixtures.busy_reads import urlopen_waiting


API_PREFIX = '/curation'
ROUTES_DIR = Path(__file__).resolve().parents[2] / 'src' / 'routes'
HTTP_TIMEOUT_S = 15
LIBRARY_ENV = 'OP_CROPWRIGHT_LIVE_LIBRARY_PROJECT'
WORKSPACE_ENV = 'OP_CROPWRIGHT_LIVE_PROJECT'
RESERVED_LIBRARY = 'core'

# The probe that opens a library screen no route names.
NO_SUCH_SCREEN = '/library/no-such-screen'

GetJson = Callable[[str], Any]


class LiveRoutesError(Exception):
    """The deployment cannot give the sweep what it needs (no project of a kind, a named project
    that is not served)."""


@dataclass(frozen=True)
class LiveRoute:
    """One route of the app as visited: `pattern` is the route as the files name it, `path` the
    address to open (None when no id could be read, with `reason`), `redirects_to` the path prefix a
    redirect-only route must land on."""

    pattern: str
    path: str | None
    required: bool = True
    reason: str = ''
    redirects_to: str = ''
    project: str = ''

    @property
    def resolved(self) -> bool:
        return self.path is not None

    @property
    def slug(self) -> str:
        """A folder-safe name of the route, the same for every run."""
        if self.pattern == '/':
            return 'root'
        text = self.pattern.removeprefix('/p/[project]').strip('/') or 'project-root'
        return re.sub(r'[^a-zA-Z0-9]+', '-', text).strip('-').lower()


def app_routes(routes_dir: Path = ROUTES_DIR) -> list[str]:
    """Every route of the app as `/p/[project]/classes`, read from the `+page.svelte` files."""
    found = [
        '/' + page.parent.relative_to(routes_dir).as_posix().removesuffix('.')
        for page in sorted(routes_dir.rglob('+page.svelte'))
    ]
    return [r.removesuffix('/') or '/' for r in found]


def sweep_routes(routes_dir: Path = ROUTES_DIR) -> list[str]:
    """The routes the read-only sweep has a test for: every route of the app but those no deployment
    can open and no other live test opens in their place (no screen, a one-time token). A test that
    could only skip is no test, and a skip the gate's list does not name fails a strict run. The video
    page stays: the writes tier opens it and `scripts/dev/gate_skips.txt` names that test."""
    return [r for r in app_routes(routes_dir) if r not in _NOT_OPENED or r == VIDEO_PAGE_ROUTE]


def http_get_json(base_url: str, path: str, environ: dict[str, str] | None = None) -> Any:
    """A GET signed in as the owner (`live_auth.sign_in_headers`); the answer parsed as JSON."""
    request = urllib.request.Request(  # the URL is the operator's own deployment
        f'{base_url.rstrip("/")}{path}',
        method='GET',
        headers=live_auth.sign_in_headers(base_url, environ),
    )
    with urlopen_waiting(request, timeout=HTTP_TIMEOUT_S) as response:
        return json.loads(response.read())


def pick_project(payload: dict[str, Any], kind: str, wanted: str | None) -> dict[str, Any]:
    """The served project the sweep opens for `kind`: `wanted` when named, else the first of that
    kind (the reserved library last). A name that is not served, or is the wrong kind, is an error:
    a sweep of the wrong project would pass for nothing."""
    projects = payload['projects']
    if wanted:
        match = next((p for p in projects if p['slug'] == wanted), None)
        if match is None:
            raise LiveRoutesError(f'project {wanted!r} is not in GET {API_PREFIX}/projects')
        if match['kind'] != kind:
            raise LiveRoutesError(f'project {wanted!r} is a {match["kind"]}, not a {kind}')
        return dict(match)
    of_kind = [p for p in projects if p['kind'] == kind]
    ordinary = [p for p in of_kind if p['slug'] != RESERVED_LIBRARY]
    if not (ordinary or of_kind):
        raise LiveRoutesError(f'GET {API_PREFIX}/projects serves no {kind} project')
    return dict((ordinary or of_kind)[0])


@dataclass(frozen=True)
class _Scope:
    """One project's reads: `get('/library/albums')` is a GET under its served prefix."""

    slug: str
    prefix: str
    api: GetJson

    def get(self, sub: str) -> Any:
        return self.api(f'{self.prefix}{sub}')


def _first(scope: _Scope, sub: str, key: str, field: str) -> str | None:
    rows = scope.get(sub).get(key) or []
    return str(rows[0][field]) if rows else None


def _first_photo(scope: _Scope) -> str | None:
    """The first photo of the first month that has one (the viewer opens by photo id)."""
    buckets = scope.get('/library/timeline/buckets?granularity=month').get('buckets') or []
    month = next((b['key'] for b in buckets if b.get('count', 0) > 0), None)
    if month is None:
        return None
    sub = f'/library/timeline/photos?bucket={quote(str(month), safe="")}&limit=1'
    return _first(scope, sub, 'photos', 'image_id')


def _preset(scope: _Scope, api: GetJson) -> tuple[str, str] | None:
    """`(kind segment, name)` of the first research preset the deployment serves: the name is read
    from the list of the kind it is opened under, since a name of one kind is a 404 under another."""
    for slug, sub in _PRESET_LISTS:
        name = _first(scope, sub, 'items', 'name')
        if name:
            return slug, name
    items = api(f'{API_PREFIX}/serving_profiles').get('items') or []
    return ('serving-profiles', str(items[0]['name'])) if items else None


# route (below `/p/[project]`) -> (the id readers, in order of the brackets; whether a missing
# id fails the sweep). Each reader gets the project scope.
_LIBRARY_IDS: dict[str, Callable[[_Scope], str | None]] = {
    '/library/albums/[albumId]': lambda s: _first(
        s, '/library/albums?limit=1', 'albums', 'album_id'
    ),
    '/library/people/[personId]': lambda s: _first(
        s, '/library/people?limit=1', 'people', 'person_id'
    ),
    '/library/people/[personId]/review': lambda s: _first(
        s, '/library/people?limit=1', 'people', 'person_id'
    ),
    '/library/events/[eventId]': lambda s: _first(
        s, '/library/events?limit=1', 'events', 'event_id'
    ),
    '/library/exclusions/[ruleId]': lambda s: _first(s, '/library/exclusions', 'rules', 'rule_id'),
    '/library/exclusions/[ruleId]/review': lambda s: _first(
        s, '/library/exclusions', 'rules', 'rule_id'
    ),
    '/library/memories/[memoryId]': lambda s: _first(
        s, '/library/memories?limit=1', 'memories', 'memory_id'
    ),
    '/library/photo/[photoId]': _first_photo,
    '/library/prints/[print_id]': lambda s: _first(
        s, '/library/prints?limit=1', 'prints', 'print_id'
    ),
    '/library/smart-albums/[smartAlbumId]': lambda s: _first(
        s, '/library/smart_albums?limit=1', 'smart_albums', 'smart_album_id'
    ),
    '/library/stacks/[group_id]': lambda s: _first(
        s, '/library/stacks?limit=1', 'stacks', 'group_id'
    ),
    '/library/things/[thingId]': lambda s: _first(
        s, '/library/meanings?limit=1', 'items', 'meaning_id'
    ),
    '/library/tracks/[trackId]': lambda s: _first(
        s, '/library/tracks?limit=1', 'tracks', 'track_id'
    ),
    '/library/vehicles/[vehicleId]': lambda s: _first(
        s, '/library/vehicles?limit=1', 'vehicles', 'vehicle_id'
    ),
}

_WORKSPACE_IDS: dict[str, Callable[[_Scope], str | None]] = {
    '/images/[image_id]': lambda s: _first(s, '/crops?limit=1', 'crops', 'image_id'),
    '/ingest/imports/[id]': lambda s: _first(
        s, '/datasets/imports?page_size=1', 'items', 'import_id'
    ),
    '/settings/ingest-profiles/[name]': lambda s: _first(s, '/ingest_profiles', 'profiles', 'name'),
    '/settings/open-vocab/[name]': lambda s: _first(s, '/open_vocab', 'sets', 'name'),
    '/settings/prompt-packs/[name]': lambda s: _first(s, '/prompt_packs', 'packs', 'name'),
    '/settings/region-profiles/[name]': lambda s: _first(s, '/region_profiles', 'profiles', 'name'),
}

# Ids that exist only after the user did something: a missing one is a note, not a failure.
_OPTIONAL = frozenset(
    {
        '/ingest/imports/[id]',
        '/images/[image_id]',
        '/settings/presets/[kind]/[name]',
        '/projects/combine/[job_id]',
        '/settings/ingest-profiles/[name]',
    }
)
# A video page asks the server to prepare the version the browser can play (a remux or transcode)
# when it opens, a write the read-only guard refuses; the writes tier opens it instead.
VIDEO_PAGE_ROUTE = '/p/[project]/library/videos/[imageId]'
VIDEO_PAGE_TEST = 'e2e/live/test_live_video_page.py'
# Routes the read-only sweep never opens, with the reason shown for the skip: no list route can name
# an id for them, or the screen writes when it opens and a writes-tier test covers it.
_NOT_OPENED = {
    '/[...unmatched]': 'it answers 404 for every address no screen names, and shows no screen',
    '/setup/[token]': (
        'no list route: a setup link exists only after an admin made one, and opening it spends it '
        '(the accounts tests of the gate open one)'
    ),
    '/unsubscribe/[token]': (
        'no list route: the link exists only in an email the server sent, and its button switches '
        'those emails off'
    ),
    VIDEO_PAGE_ROUTE: (
        'the screen writes when it opens (it starts the playable version): covered by the '
        f'writes tier, {VIDEO_PAGE_TEST}'
    ),
}
# The preset kind the sweep opens the list page on, and the project-scoped lists of every kind
# (route segment, list route) the editor page is opened from.
_PRESET_KIND = 'cluster-profiles'
_PRESET_LISTS = (
    ('cluster-profiles', '/cluster_profiles'),
    ('assist-loop-presets', '/assist_loop_presets'),
    ('near-dup-profiles', '/near_dup_profiles'),
)


def resolve_routes(
    routes: list[str],
    api: GetJson,
    projects: dict[str, Any],
    *,
    library: str | None = None,
    workspace: str | None = None,
) -> list[LiveRoute]:
    """Every route in `routes` as an address to open. `api(path)` is a GET of the deployment
    (`/curation/...`) returning parsed JSON. Reads happen once per route; a failed read leaves that
    route unresolved with the reason, never aborting the others."""
    library_row = pick_project(projects, 'library', library)
    workspace_row = pick_project(projects, 'workspace', workspace)
    lib = _Scope(library_row['slug'], library_row['prefix'], api)
    ws = _Scope(workspace_row['slug'], workspace_row['prefix'], api)
    others = [] if library else _other_libraries(projects, lib.slug, api)
    return [_resolve_one(route, api, lib, ws, others, projects) for route in routes]


def root_redirect(projects: dict[str, Any]) -> str:
    """The path prefix `/` lands on in a fresh browser, by the product's own rule
    (`frontend/src/lib/projects/signInHome.ts`): the default project (the served `default_slug` when
    selectable, else the first selectable one) when it is a library, else the only library; with several
    libraries the one this tab used last, and the sweep's browser has used none, so the project list."""
    selectable = [p for p in projects['projects'] if p['selectable']]
    default = next((p for p in selectable if p['slug'] == projects['default_slug']), None)
    default = default or next(iter(selectable), None)
    if default is not None and default['kind'] == 'library':
        return '/p/'
    libraries = [p for p in selectable if p['kind'] == 'library']
    return '/projects' if len(libraries) > 1 else '/p/'


def _other_libraries(projects: dict[str, Any], chosen: str, api: GetJson) -> list[_Scope]:
    """The served library projects besides `chosen`, the reserved one last."""
    rest = [p for p in projects['projects'] if p['kind'] == 'library' and p['slug'] != chosen]
    rest.sort(key=lambda p: p['slug'] == RESERVED_LIBRARY)
    return [_Scope(p['slug'], p['prefix'], api) for p in rest]


def _resolve_one(
    route: str,
    api: GetJson,
    lib: _Scope,
    ws: _Scope,
    others: list[_Scope],
    projects: dict[str, Any],
) -> LiveRoute:
    if route == '/':
        return LiveRoute(route, '/', redirects_to=root_redirect(projects))
    if route in _NOT_OPENED:
        return LiveRoute(route, None, False, _NOT_OPENED[route])
    if route in _PUBLIC_IDS:
        return _resolve_public(route, api, lib, projects)
    if not route.startswith('/p/[project]'):
        return LiveRoute(route, route)
    sub = route.removeprefix('/p/[project]')
    scope = lib if sub.startswith('/library') else ws
    base = f'/p/{scope.slug}'
    if sub == '':
        return LiveRoute(route, base, redirects_to=f'{base}/', project=scope.slug)
    if sub == '/library/[...screen]':
        return LiveRoute(route, f'{base}{NO_SUCH_SCREEN}', project=scope.slug)
    if '[' not in sub:
        return LiveRoute(route, f'{base}{sub}', project=scope.slug)
    return _resolve_with_ids(route, sub, scope, api, base, others if scope is lib else [])


# Pages outside a project whose id comes from a list the owner reads: an active share link with a custom
# address is `/s/<slug>` (the seed and the writes tier make one, `live_seeds.ensure_share_link`); an active
# link is `/s/l/<link_id>`, the page that resumes a visit this browser opened: the sweep's fresh browser has
# none, so the server answers its one 404 and the page shows the refusal (`ALLOWED_4XX_5XX` of
# `live/conftest.py`); an album or a partner shared with the owner; a combine job is found through the
# project it built. Value: what is missing when the list is empty, and whether that fails.
_PUBLIC_IDS = {
    '/s/[slug]': ('the library project has no active share link with a custom address', True),
    '/s/l/[link_id]': ('the library project has no active share link', True),
    '/shared/albums/[share_id]': ('no album is shared with the owner', True),
    '/shared/partners/[partner_id]': ('no partner shares with the owner', True),
    '/projects/combine/[job_id]': ('no combine job exists: the acceptance run makes one', True),
}
LINK_PAGE_LIMIT = 100


def _resolve_public(route: str, api: GetJson, lib: _Scope, projects: dict[str, Any]) -> LiveRoute:
    empty, required = _PUBLIC_IDS[route]
    try:
        found = _public_id(route, api, lib, projects)
    except (OSError, ValueError, KeyError) as exc:
        return LiveRoute(route, None, required, f'reading its id failed: {exc}', '', lib.slug)
    if found is None:
        return LiveRoute(route, None, required, empty, '', lib.slug)
    return LiveRoute(route, _fill('', route, found), required, '', '', lib.slug)


def _public_id(route: str, api: GetJson, lib: _Scope, projects: dict[str, Any]) -> str | None:
    if route == '/projects/combine/[job_id]':
        return _combine_job(api, projects)
    if route == '/shared/albums/[share_id]':
        return _first_of(api(f'{API_PREFIX}/shared'), 'albums', 'share_id')
    if route == '/shared/partners/[partner_id]':
        return _first_of(api(f'{API_PREFIX}/shared/partners'), 'partners', 'partner_id')
    links = lib.get(f'/library/shares/links?limit={LINK_PAGE_LIMIT}').get('links') or []
    active = [link for link in links if link.get('state') == 'active']
    if route == '/s/l/[link_id]':
        return str(active[0]['link_id']) if active else None
    return next((str(link['slug']) for link in active if link.get('slug')), None)


def _first_of(page: dict[str, Any], key: str, field: str) -> str | None:
    rows = page.get(key) or []
    return str(rows[0][field]) if rows else None


def _combine_job(api: GetJson, projects: dict[str, Any]) -> str | None:
    """The newest combine job of the first project a combine built."""
    for row in projects['projects']:
        if (row.get('origin') or {}).get('kind') == 'combine':
            jobs = api(f'{row["prefix"]}/jobs?kind=combine&limit=1').get('items') or []
            if jobs:
                return str(jobs[0]['id'])
    return None


def _resolve_with_ids(
    route: str, sub: str, scope: _Scope, api: GetJson, base: str, others: list[_Scope]
) -> LiveRoute:
    required = sub not in _OPTIONAL
    try:
        if sub == '/settings/presets/[kind]':
            return LiveRoute(route, f'{base}/settings/presets/{_PRESET_KIND}', project=scope.slug)
        if sub == '/settings/presets/[kind]/[name]':
            preset = _preset(scope, api)
            path = (
                None
                if preset is None
                else f'{base}/settings/presets/{preset[0]}/{quote(preset[1])}'
            )
            return _found(route, path, required, scope, 'no research preset is served')
        if sub == '/settings/models/vlm/[name]':
            rows = api(f'{API_PREFIX}/vlm/endpoints').get('endpoints') or []
            path = f'{base}/settings/models/vlm/{quote(str(rows[0]["name"]))}' if rows else None
            return _found(route, path, True, scope, 'GET /vlm/endpoints serves no endpoint')
        reader = (_LIBRARY_IDS | _WORKSPACE_IDS).get(sub)
        if reader is None:
            return LiveRoute(
                route, None, True, f'no id source is defined for {sub}', '', scope.slug
            )
        found = reader(scope)
    except (OSError, ValueError, KeyError) as exc:
        return LiveRoute(route, None, required, f'reading its id failed: {exc}', '', scope.slug)
    tried = [scope.slug]
    if found is None:
        for other in others:
            tried.append(other.slug)
            found = _first_readable(reader, other)
            if found is not None:
                scope, base = other, f'/p/{other.slug}'
                break
    path = None if found is None else _fill(base, sub, found)
    return _found(route, path, required, scope, 'the list the screen reads is empty', tried)


def _first_readable(reader: Callable[[_Scope], str | None], scope: _Scope) -> str | None:
    """The id of another project's list, or None when it is empty or cannot be read there."""
    try:
        return reader(scope)
    except (OSError, ValueError, KeyError):
        return None


def _fill(base: str, sub: str, value: str) -> str:
    head, _, rest = sub.partition('[')
    tail = rest.partition(']')[2]
    return f'{base}{head}{quote(value, safe="")}{tail}'


def _found(
    route: str,
    path: str | None,
    required: bool,
    scope: _Scope,
    empty: str,
    tried: list[str] | None = None,
) -> LiveRoute:
    if path is None:
        more = f', also tried {", ".join(tried[1:])}' if tried and len(tried) > 1 else ''
        return LiveRoute(
            route, None, required, f'{empty} (project {scope.slug}{more})', '', scope.slug
        )
    return LiveRoute(route, path, required, '', '', scope.slug)


def resolve_live(
    base_url: str,
    routes: list[str] | None = None,
    environ: dict[str, str] | None = None,
) -> list[LiveRoute]:
    """All routes of the app, resolved against the deployment at `base_url` (its nginx, which
    proxies the API prefix), with the project names and sign-in of the environment."""
    env = os.environ if environ is None else environ

    def api(path: str) -> Any:
        return http_get_json(base_url, path, env)

    return resolve_routes(
        app_routes() if routes is None else routes,
        api,
        api(f'{API_PREFIX}/projects?limit=200'),
        library=env.get(LIBRARY_ENV) or None,
        workspace=env.get(WORKSPACE_ENV) or None,
    )


def unresolved_failures(routes: list[LiveRoute]) -> list[str]:
    """One line per route that is required and has no address: the sweep fails on these."""
    return [f'{r.pattern}: {r.reason}' for r in routes if not r.resolved and r.required]
