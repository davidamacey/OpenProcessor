"""The live mode of the audit tooling and the route table it shares with the live tier.

No stack, no app: a small fake deployment (the owner's session cookie, a few list routes, pages that are plain HTML)
stands where the nginx of a real one would. These tests prove the tools' own behaviour: ids come from
the API, the owner's session is sent, a write is refused before it leaves, a missing id is a failure. What a
real deployment says is the gate's to find: pending gate run.
"""

from __future__ import annotations

import concurrent.futures
import http.server
import importlib
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Error as PlaywrightError


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
collect_controls = importlib.import_module('collect_controls')
collect_words = importlib.import_module('collect_words')
press_controls = importlib.import_module('press_controls')
live_views = importlib.import_module('live_views')
live_routes = importlib.import_module('fixtures.live_routes')
live_auth = importlib.import_module('fixtures.live_auth')

FRONTEND = Path(__file__).resolve().parents[2]
REPO = FRONTEND.parent
PHOTO_ROUTE = '/p/[project]/library/photo/[photoId]'
ALBUM_ROUTE = '/p/[project]/library/albums/[albumId]'
PAGE = '<main><h1>A screen</h1><button style="width:80px;height:32px">Save</button></main>'
WRITER = (
    '<main><h1>Writer</h1><button id="go" style="width:80px;height:32px" onclick="'
    "fetch('/curation/projects/lib/library/photos/trash',{method:'POST'}).catch(()=>{})"
    '">Trash</button></main>'
)
SHOWS_ANSWER = (
    '<main><h1>Shows</h1><p id="out"></p><button id="go" style="width:80px;height:32px" onclick="'
    "fetch('/curation/projects/lib/library/photos/trash',{method:'POST'})"
    ".then(async r=>{document.getElementById('out').textContent=r.status+' '+(await r.json()).detail.message})"
    '">Trash</button></main>'
)
HASHED_ASSETS = '/_app/immutable/'
BOOTED = '<main><h1>A screen</h1><script src="/_app/immutable/app.js"></script></main>'


def projects_payload() -> dict[str, Any]:
    rows = [
        {'slug': 'core', 'kind': 'library', 'prefix': '/curation/projects/core'},
        {'slug': 'lib', 'kind': 'library', 'prefix': '/curation/projects/lib'},
        {'slug': 'ws', 'kind': 'workspace', 'prefix': '/curation/projects/ws'},
    ]
    return {'projects': [{**row, 'selectable': True} for row in rows], 'default_slug': 'ws'}


def library_lists(*, photos: bool = True) -> dict[str, Any]:
    """The answers of the list routes the route table reads, for project `lib`."""
    base = '/curation/projects/lib/library'
    return {
        f'{base}/albums': {'albums': [{'album_id': 'alb 1'}]},
        f'{base}/people': {'people': [{'person_id': 'per-1'}]},
        f'{base}/smart_albums': {'smart_albums': [{'smart_album_id': 'sa-1'}]},
        f'{base}/tracks': {'tracks': [{'track_id': 'trk-1'}]},
        f'{base}/timeline/buckets': {
            'buckets': [{'key': 'none', 'count': 0}, {'key': '2026-07', 'count': 3}]
        },
        f'{base}/timeline/photos': {'photos': [{'image_id': 'img-9'}] if photos else []},
    }


def fake_api(answers: dict[str, Any]) -> Any:
    calls: list[str] = []

    def api(path: str) -> Any:
        calls.append(path)
        key = path.split('?', 1)[0]
        if key == '/curation/projects':
            return projects_payload()
        if key not in answers:
            raise OSError(f'404 {key}')
        return answers[key]

    api.calls = calls  # type: ignore[attr-defined]
    return api


def resolve(routes: list[str], answers: dict[str, Any]) -> dict[str, Any]:
    api = fake_api(answers)
    found = live_routes.resolve_routes(routes, api, api('/curation/projects'))
    return {r.pattern: r for r in found}


# ---- the route table


def test_every_route_of_the_app_gets_an_address_or_a_reason():
    routes = live_routes.app_routes()
    found = resolve(routes, library_lists())
    assert list(found) == routes
    for route in found.values():
        assert route.resolved or route.reason, route.pattern
        assert '[' not in (route.path or ''), route.path


def test_ids_come_from_the_list_routes_of_the_library_project_not_the_core_or_workspace():
    found = resolve([PHOTO_ROUTE, ALBUM_ROUTE], library_lists())
    assert found[PHOTO_ROUTE].path == '/p/lib/library/photo/img-9'
    assert found[ALBUM_ROUTE].path == '/p/lib/library/albums/alb%201'  # the id is escaped


def test_the_photo_id_is_read_from_the_first_month_that_has_photos():
    api = fake_api(library_lists())
    live_routes.resolve_routes([PHOTO_ROUTE], api, api('/curation/projects'))
    asked = [c for c in api.calls if 'timeline/photos' in c]
    assert asked == ['/curation/projects/lib/library/timeline/photos?bucket=2026-07&limit=1']


def test_a_library_screen_with_no_id_is_a_failure_that_names_why():
    found = resolve([PHOTO_ROUTE], library_lists(photos=False))
    assert not found[PHOTO_ROUTE].resolved
    assert found[PHOTO_ROUTE].required
    (line,) = live_routes.unresolved_failures(list(found.values()))
    assert line.startswith(PHOTO_ROUTE) and 'project lib' in line


def test_a_middle_photo_is_opened_beside_the_first_so_both_arrows_are_on():
    answers = library_lists()
    answers['/curation/projects/lib/library/timeline/photos'] = {
        'photos': [{'image_id': f'img-{i}'} for i in range(5)]
    }
    api = fake_api(answers)
    routes = live_routes.resolve_routes([PHOTO_ROUTE], api, api('/curation/projects'))
    middle = live_views.middle_photo_route(routes, api)
    assert middle.path == '/p/lib/library/photo/img-2'
    assert [v.path for v in live_views.views_of([*routes, middle])] == [
        '/p/lib/library/photo/img-0',
        '/p/lib/library/photo/img-2',
    ]


def test_a_month_with_two_photos_leaves_a_note_not_a_failure():
    answers = library_lists()
    answers['/curation/projects/lib/library/timeline/photos'] = {
        'photos': [{'image_id': 'a'}, {'image_id': 'b'}]
    }
    api = fake_api(answers)
    routes = live_routes.resolve_routes([PHOTO_ROUTE], api, api('/curation/projects'))
    middle = live_views.middle_photo_route(routes, api)
    assert not middle.resolved and not middle.required and 'three photos' in middle.reason
    assert live_views.middle_photo_route([], api) is None


MEMORY_ROUTE = '/p/[project]/library/memories/[memoryId]'
STACK_ROUTE = '/p/[project]/library/stacks/[group_id]'
RULE_ROUTE = '/p/[project]/library/exclusions/[ruleId]'
TRACK_ROUTE = '/p/[project]/library/tracks/[trackId]'


def test_a_memory_and_a_stack_are_opened_by_the_first_of_their_lists():
    answers = library_lists() | {
        '/curation/projects/lib/library/memories': {'memories': [{'memory_id': 'mem-1'}]},
        '/curation/projects/lib/library/stacks': {'stacks': [{'group_id': 'grp-1'}]},
    }
    found = resolve([MEMORY_ROUTE, STACK_ROUTE], answers)
    assert found[MEMORY_ROUTE].path == '/p/lib/library/memories/mem-1'
    assert found[STACK_ROUTE].path == '/p/lib/library/stacks/grp-1'


PRINT_ROUTE = '/p/[project]/library/prints/[print_id]'
VEHICLE_ROUTE = '/p/[project]/library/vehicles/[vehicleId]'


def test_a_print_and_a_vehicle_are_opened_by_the_first_of_their_lists():
    answers = library_lists() | {
        '/curation/projects/lib/library/prints': {'prints': [{'print_id': 'prn-1'}]},
        '/curation/projects/lib/library/vehicles': {'vehicles': [{'vehicle_id': 'veh-1'}]},
    }
    found = resolve([PRINT_ROUTE, VEHICLE_ROUTE], answers)
    assert found[PRINT_ROUTE].path == '/p/lib/library/prints/prn-1'
    assert found[VEHICLE_ROUTE].path == '/p/lib/library/vehicles/veh-1'


def test_a_list_that_is_empty_in_the_chosen_library_is_read_from_another_library_project():
    # project `lib` is the first library, `core` the reserved one; the rules and the memories sit in `other`
    rows = projects_payload()['projects']
    rows.insert(2, {'slug': 'other', 'kind': 'library', 'prefix': '/curation/projects/other'})
    answers = library_lists() | {
        '/curation/projects/lib/library/exclusions': {'rules': []},
        '/curation/projects/lib/library/memories': {'memories': []},
        '/curation/projects/other/library/exclusions': {'rules': [{'rule_id': 'rule-7'}]},
        '/curation/projects/other/library/memories': {'memories': [{'memory_id': 'mem-3'}]},
    }

    def api(path: str) -> Any:
        key = path.split('?', 1)[0]
        if key == '/curation/projects':
            return {'projects': rows}
        if key not in answers:
            raise OSError(f'404 {key}')
        return answers[key]

    found = live_routes.resolve_routes(
        [RULE_ROUTE, MEMORY_ROUTE, ALBUM_ROUTE], api, api('/curation/projects')
    )
    by = {r.pattern: r for r in found}
    assert by[RULE_ROUTE].path == '/p/other/library/exclusions/rule-7'
    assert by[RULE_ROUTE].project == 'other'
    assert by[MEMORY_ROUTE].path == '/p/other/library/memories/mem-3'
    assert (
        by[ALBUM_ROUTE].path == '/p/lib/library/albums/alb%201'
    )  # a list that has ids stays in `lib`


def test_a_list_empty_in_every_library_project_is_a_failure_naming_each_project():
    answers = library_lists() | {
        '/curation/projects/lib/library/tracks': {'tracks': []},
        '/curation/projects/core/library/tracks': {'tracks': []},
    }
    found = resolve([TRACK_ROUTE], answers)
    assert not found[TRACK_ROUTE].resolved and found[TRACK_ROUTE].required
    assert 'project lib' in found[TRACK_ROUTE].reason and 'core' in found[TRACK_ROUTE].reason


def test_a_named_library_project_is_the_only_one_read():
    answers = library_lists() | {
        '/curation/projects/lib/library/tracks': {'tracks': []},
        '/curation/projects/core/library/tracks': {'tracks': [{'track_id': 'trk-9'}]},
    }
    api = fake_api(answers)
    found = live_routes.resolve_routes([TRACK_ROUTE], api, api('/curation/projects'), library='lib')
    assert not found[0].resolved


PRESET_ROUTE = '/p/[project]/settings/presets/[kind]/[name]'


def test_a_preset_is_opened_under_the_kind_its_name_was_read_from():
    # The near-duplicate list has a "default"; the cluster-profile list is empty. Opening
    # cluster-profiles/default asked for a document that does not exist and the page answered 404.
    answers = {
        '/curation/projects/ws/cluster_profiles': {'items': []},
        '/curation/projects/ws/assist_loop_presets': {'items': []},
        '/curation/projects/ws/near_dup_profiles': {'items': [{'name': 'default'}]},
    }
    found = resolve([PRESET_ROUTE], answers)
    assert found[PRESET_ROUTE].path == '/p/ws/settings/presets/near-dup-profiles/default'


def test_a_preset_falls_back_to_the_serving_profile_of_the_deployment():
    answers = {
        '/curation/projects/ws/cluster_profiles': {'items': []},
        '/curation/projects/ws/assist_loop_presets': {'items': []},
        '/curation/projects/ws/near_dup_profiles': {'items': []},
        '/curation/serving_profiles': {'items': [{'name': 'two gpus'}]},
    }
    found = resolve([PRESET_ROUTE], answers)
    assert found[PRESET_ROUTE].path == '/p/ws/settings/presets/serving-profiles/two%20gpus'


def test_a_read_that_fails_leaves_only_that_route_unresolved():
    answers = library_lists()
    del answers['/curation/projects/lib/library/albums']
    found = resolve([PHOTO_ROUTE, ALBUM_ROUTE], answers)
    assert found[PHOTO_ROUTE].resolved
    assert not found[ALBUM_ROUTE].resolved
    assert '404' in found[ALBUM_ROUTE].reason


def test_an_id_that_exists_only_after_a_user_act_is_a_note_not_a_failure():
    routes = ['/p/[project]/ingest/imports/[id]']
    found = resolve(routes, {'/curation/projects/ws/datasets/imports': {'items': []}})
    assert not any(r.resolved or r.required for r in found.values())
    assert live_routes.unresolved_failures(list(found.values())) == []


def test_the_video_page_is_not_opened_read_only_and_names_the_writes_test_that_covers_it():
    route = live_routes.VIDEO_PAGE_ROUTE
    found = resolve([route], library_lists())[route]
    assert not found.resolved
    assert not found.required
    assert 'writes tier' in found.reason and live_routes.VIDEO_PAGE_TEST in found.reason
    assert live_routes.unresolved_failures([found]) == []
    assert (FRONTEND / live_routes.VIDEO_PAGE_TEST).is_file()


def test_the_gate_skip_list_names_the_video_page_skip_of_the_sweep():
    sys.path.insert(0, str(REPO / 'scripts' / 'dev'))
    gate_skips = importlib.import_module('gate_skips')
    route = live_routes.VIDEO_PAGE_ROUTE
    reason = f'{route}: {resolve([route], library_lists())[route].reason}'
    test_id = f'e2e/live/test_route_sweep.py::test_every_app_route_mounts_with_real_ids[{route}]'
    entry = gate_skips.find_entry(gate_skips.load_skip_list(), test_id, reason)
    assert entry is not None
    # the covering test is a test of the file the route's own record names, run by the writes tier
    assert entry.tier == 'fe-live-writes'
    assert entry.covering_test is not None
    assert (
        f'def {entry.covering_test.pattern}('
        in (FRONTEND / live_routes.VIDEO_PAGE_TEST).read_text()
    )


def test_redirect_routes_are_opened_and_say_where_they_must_land():
    found = resolve(['/', '/p/[project]'], {})
    assert found['/'].redirects_to == '/projects'  # two libraries and neither is the default
    assert found['/p/[project]'].path == '/p/ws'
    assert live_views.views_of(list(found.values())) == []  # a redirect shows no screen of its own


@pytest.mark.parametrize(
    ('rows', 'default', 'landing'),
    [
        ([('lib', 'library', True), ('ws', 'workspace', True)], 'ws', '/p/'),
        ([('core', 'library', True), ('lib', 'library', True)], 'lib', '/p/'),
        (
            [('core', 'library', False), ('lib', 'library', True), ('ws', 'workspace', True)],
            'ws',
            '/p/',
        ),
        (
            [('core', 'library', True), ('lib', 'library', True), ('ws', 'workspace', True)],
            'ws',
            '/projects',
        ),
        (
            [('ws', 'workspace', True), ('lib', 'library', True), ('core', 'library', True)],
            'gone',
            '/projects',
        ),
        ([('lib', 'library', True), ('core', 'library', True)], 'gone', '/p/'),
        ([('ws', 'workspace', True)], 'ws', '/p/'),
    ],
)
def test_the_root_lands_where_the_products_own_rule_sends_a_fresh_browser(rows, default, landing):
    payload = {
        'projects': [{'slug': s, 'kind': k, 'selectable': ok} for s, k, ok in rows],
        'default_slug': default,
    }
    assert live_routes.root_redirect(payload) == landing


def test_the_unknown_library_screen_is_opened_under_the_library_project():
    found = resolve(['/p/[project]/library/[...screen]'], {})
    assert found['/p/[project]/library/[...screen]'].path == '/p/lib/library/no-such-screen'


def test_the_named_project_wins_and_a_wrong_kind_or_unserved_name_is_refused():
    payload = projects_payload()
    assert live_routes.pick_project(payload, 'library', None)['slug'] == 'lib'  # not core
    assert live_routes.pick_project(payload, 'library', 'core')['slug'] == 'core'
    with pytest.raises(live_routes.LiveRoutesError, match='not a library'):
        live_routes.pick_project(payload, 'library', 'ws')
    with pytest.raises(live_routes.LiveRoutesError, match='not in GET'):
        live_routes.pick_project(payload, 'workspace', 'ghost')
    only_core = {'projects': [payload['projects'][0]]}
    assert live_routes.pick_project(only_core, 'library', None)['slug'] == 'core'
    with pytest.raises(live_routes.LiveRoutesError, match='no workspace'):
        live_routes.pick_project(only_core, 'workspace', None)


def test_a_view_has_a_folder_safe_slug_per_route():
    slugs = {r.slug for r in resolve(live_routes.app_routes(), library_lists()).values()}
    assert len(slugs) == len(live_routes.app_routes())
    assert all(s.replace('-', '').isalnum() for s in slugs)


def test_the_sweep_has_no_test_for_a_route_that_could_only_skip():
    """Under the gate's strict mode a skip no line of scripts/dev/gate_skips.txt names is a failure. A route no
    deployment can open (no screen, or a one-time token) has no sweep test; the video page keeps its test
    because the list names the writes-tier test that opens it."""
    swept = live_routes.sweep_routes()
    left_out = set(live_routes.app_routes()) - set(swept)
    assert left_out == {'/[...unmatched]', '/setup/[token]', '/unsubscribe/[token]'}
    never = resolve(sorted(left_out), library_lists())
    assert all(r.path is None and not r.required for r in never.values())
    assert live_routes.VIDEO_PAGE_ROUTE in swept
    skips = (REPO / 'scripts' / 'dev' / 'gate_skips.txt').read_text()
    assert 'library/videos/\\[imageId\\]' in skips


# ---- the login


@pytest.fixture
def fresh_sessions(monkeypatch):
    """The module signs in once per address and process; each test starts without one."""
    monkeypatch.setattr(live_auth, '_SESSIONS', {})


def test_no_login_means_no_headers_and_a_key_is_a_bearer_header(fresh_sessions):
    assert live_auth.sign_in_headers('http://app', {}) == {}
    assert live_auth.sign_in_headers('http://app', {'OP_API_KEY': 'op_k'}) == {
        'Authorization': 'Bearer op_k'
    }


def test_the_session_comes_from_its_file_as_a_cookie_with_the_origin_the_server_allows(
    tmp_path, fresh_sessions
):
    session = tmp_path / 'session'
    session.write_text('tok123\n')
    env = {'OP_LIVE_SESSION_FILE': str(session)}
    assert live_auth.sign_in_headers('http://app', env) == {
        'Cookie': f'{live_auth.SESSION_COOKIE}=tok123',
        'Origin': 'http://app',
    }
    env['OP_LIVE_ORIGIN'] = 'https://front'
    assert live_auth.sign_in_headers('http://app', env)['Origin'] == 'https://front'


def test_with_a_key_and_a_login_the_calls_send_the_key_and_the_browser_still_gets_a_session(
    tmp_path, fresh_sessions
):
    """A browser cannot send a key: with only the key in the environment every page of a live run opened
    on the sign-in screen. The key stays the header of the plain HTTP calls."""
    session = tmp_path / 'session'
    session.write_text('tok123\n')
    env = {'OP_API_KEY': 'op_k', 'OP_LIVE_SESSION_FILE': str(session)}
    assert live_auth.session_cookie('http://app', env) == 'tok123'
    assert live_auth.sign_in_headers('http://app', env) == {'Authorization': 'Bearer op_k'}
    assert live_auth.session_cookie('http://other', {'OP_API_KEY': 'op_k'}) is None


def test_a_half_set_or_unreadable_login_is_an_error_not_an_anonymous_run(tmp_path, fresh_sessions):
    with pytest.raises(live_auth.LiveAuthError, match='cannot read'):
        live_auth.sign_in_headers('http://app', {'OP_LIVE_OWNER_EMAIL': 'o@example.org'})
    with pytest.raises(live_auth.LiveAuthError, match='cannot read'):
        live_auth.sign_in_headers('http://app', {'OP_LIVE_SESSION_FILE': str(tmp_path / 'missing')})
    empty = tmp_path / 'empty'
    empty.write_text('\n')
    with pytest.raises(live_auth.LiveAuthError, match='empty'):
        live_auth.sign_in_headers('http://app', {'OP_LIVE_SESSION_FILE': str(empty)})


# ---- a fake deployment


class Deployment:
    """What the live tools talk to: the owner's session cookie, JSON under `/curation`, HTML pages elsewhere."""

    def __init__(self, answers: dict[str, Any], pages: dict[str, str], login: str) -> None:
        self.requests: list[tuple[str, str, bool]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def _answer(self) -> None:
                path = self.path.split('?', 1)[0]
                authed = f'{live_auth.SESSION_COOKIE}={login}' in self.headers.get('Cookie', '')
                outer.requests.append((self.command, path, authed))
                if not authed:
                    self.send_response(401)
                    self.end_headers()
                    return
                if path == '/curation/projects':
                    body, kind = json.dumps(projects_payload()), 'application/json'
                elif path in answers:
                    body, kind = json.dumps(answers[path]), 'application/json'
                elif path.startswith('/curation/'):
                    body, kind = '{}', 'application/json'
                elif path.startswith(HASHED_ASSETS):
                    body, kind = 'window.booted = true;', 'text/javascript'
                else:
                    body, kind = pages.get(path, PAGE), 'text/html'
                self.send_response(200)
                self.send_header('Content-Type', kind)
                if path.startswith(HASHED_ASSETS):  # as nginx.conf serves SvelteKit's hashed files
                    self.send_header('Cache-Control', 'public, max-age=31536000')
                self.end_headers()
                self.wfile.write(body.encode())

        for verb in ('do_GET', 'do_POST', 'do_DELETE'):  # the handler's own method names
            setattr(Handler, verb, Handler._answer)
        self.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> Deployment:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.thread.join(timeout=5)

    def writes(self) -> list[tuple[str, str, bool]]:
        return [r for r in self.requests if r[0] not in ('GET', 'HEAD')]


@pytest.fixture
def login_env(tmp_path, monkeypatch):
    """The owner's session, as the gate's bootstrap row leaves it in a file; the value the fake accepts."""
    session = tmp_path / 'session'
    session.write_text('s3cret\n')
    monkeypatch.delenv('OP_API_KEY', raising=False)
    monkeypatch.setenv('OP_LIVE_SESSION_FILE', str(session))
    return 's3cret'


def outside_the_event_loop(call):
    """The sync Playwright API refuses to start inside pytest-playwright's running loop."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(call).result(timeout=180)


def only_routes(monkeypatch, routes: list[str]) -> None:
    """Resolve just `routes` of the app, so a test opens a few pages, not every screen."""
    monkeypatch.setattr(
        live_views,
        'resolve',
        lambda app_url: live_routes.resolve_live(app_url, routes=routes),
    )


def test_a_live_run_sends_the_session_resolves_ids_from_the_api_and_writes_nothing(
    tmp_path, monkeypatch, login_env
):
    only_routes(monkeypatch, [PHOTO_ROUTE])
    with Deployment(library_lists(), {}, login_env) as site:
        out = tmp_path / 'out'
        code = outside_the_event_loop(
            lambda: collect_controls.main([str(out), '--live', '--app-url', site.url])
        )
    report = json.loads((out / 'controls.json').read_text())
    assert code == 0, report
    assert [r['view'] for r in report['results']] == ['library-photo-photoid'] * len(
        collect_controls.WIDTHS
    )
    assert report['uncovered_routes'] == []
    assert (out / 'library-photo-photoid' / 'full-1440.png').stat().st_size > 0
    page_loads = [r for r in site.requests if r[1] == '/p/lib/library/photo/img-9']
    assert any(authed for _m, _p, authed in page_loads)  # the browser sent the session cookie
    assert all(authed for _m, p, authed in site.requests if p.startswith('/curation/'))
    assert site.writes() == []


def test_a_live_run_without_an_address_refuses_to_start(tmp_path, monkeypatch):
    monkeypatch.delenv('E2E_APP_URL', raising=False)  # run-e2e.mjs sets it for every run
    with pytest.raises(SystemExit, match='--app-url'):
        collect_controls.main([str(tmp_path / 'out'), '--live'])


def test_a_live_run_whose_deployment_cannot_be_read_says_so(tmp_path, monkeypatch, login_env):
    with pytest.raises(SystemExit, match='cannot read the deployment'):
        collect_controls.main([str(tmp_path / 'out'), '--live', '--app-url', 'http://127.0.0.1:9'])


def test_a_screen_whose_id_cannot_be_read_fails_the_run_and_is_listed(
    tmp_path, monkeypatch, login_env
):
    only_routes(monkeypatch, [PHOTO_ROUTE])
    with Deployment(library_lists(photos=False), {}, login_env) as site:
        out = tmp_path / 'out'
        code = outside_the_event_loop(
            lambda: collect_controls.main([str(out), '--live', '--app-url', site.url])
        )
    report = json.loads((out / 'controls.json').read_text())
    assert code == 1
    assert report['uncovered_routes'] and PHOTO_ROUTE in report['uncovered_routes'][0]
    assert report['unresolved_routes'][0]['required'] is True


def test_a_live_run_of_the_words_script_collects_the_words_of_the_deployments_screens(
    tmp_path, monkeypatch, login_env
):
    only_routes(monkeypatch, [PHOTO_ROUTE])
    with Deployment(library_lists(), {}, login_env) as site:
        out = tmp_path / 'out'
        code = outside_the_event_loop(
            lambda: collect_words.main([str(out), '--live', '--app-url', site.url])
        )
    results = json.loads((out / 'words.json').read_text())['results']
    assert code == 0, [r['failures'] for r in results]
    words = results[0]['words']
    assert ('heading', 'A screen') in {(w['kind'], w['text']) for w in words}


def test_a_press_that_would_write_is_refused_before_it_leaves_and_is_not_a_failure(
    page, tmp_path, login_env
):
    with Deployment({}, {'/p/lib/writer': WRITER}, login_env) as site:
        context = collect_controls.audit_context(page.context.browser, 1440)
        live_page = context.new_page()
        log = collect_controls.PageLog(live_page)
        view = live_views.states.View('writer', '/p/lib/writer', ())
        live_views.open_live(live_page, site.url, view, log)
        records = press_controls.press_all(live_page, log)
        context.close()
    press = next(r for r in records if r['name'] == 'Trash')
    assert press['blocked_writes'] == [
        f'POST {site.url}/curation/projects/lib/library/photos/trash'
    ]
    assert press['changed'] is True
    assert press_controls.press_failures(press) == []
    assert log.failed_requests == []
    assert site.writes() == []


def live_session(browser, site):
    view = live_views.states.View('booted', '/p/lib/booted', ())
    state = live_views.states.State('full', live_views.no_stub)
    return collect_controls.Session(browser, site.url, view, state, 1440, live=True)


def test_a_live_state_opened_again_takes_the_hashed_files_from_the_browsers_cache(page, login_env):
    # Playwright turns the browser's HTTP cache off for a page with a route or a login, so every
    # reopen of a press run fetched and compiled the whole bundle again.
    with Deployment({}, {'/p/lib/booted': BOOTED}, login_env) as site:
        session = live_session(page.context.browser, site)
        try:
            session.reopen()
            session.reopen()
            session.reopen()
        finally:
            session.close()
    answered = [r for r in site.requests if r[1].startswith(HASHED_ASSETS) and r[2]]
    assert len(answered) == 1


def test_a_press_that_leaves_the_screen_records_where_the_reopen_took_its_time(page, login_env):
    leaving = '<main><h1>A screen</h1><a href="/p/lib/other">Away</a></main>'
    with Deployment({}, {'/p/lib/booted': leaving}, login_env) as site:
        session = live_session(page.context.browser, site)
        try:
            session.reopen()

            def reopen():
                session.reopen()
                return session.page, session.log

            records = press_controls.press_all(session.page, session.log, reopen)
        finally:
            session.close()
    away = next(r for r in records if r['name'] == 'Away')
    assert set(away['reopen_parts_ms']) == {'goto', 'mounted', 'loaded', 'idle'}
    # Playwright's `networkidle` needs 500 ms with no request, counted from the last one; the last request
    # ends when `goto` returns, so the three waits after it add up to that period. A loaded host spends part
    # of it in `mounted` and `loaded`, which left `idle` alone at 372 ms (under 400), so the sum is what is
    # compared, not the one part.
    after_goto = {k: v for k, v in away['reopen_parts_ms'].items() if k != 'goto'}
    assert sum(after_goto.values()) >= 400, after_goto
    assert sum(away['reopen_parts_ms'].values()) <= away['reopen_ms']


def test_the_write_guard_still_refuses_a_write_while_the_cache_is_on(page, login_env):
    with Deployment({}, {'/p/lib/booted': WRITER}, login_env) as site:
        session = live_session(page.context.browser, site)
        try:
            session.reopen()
            session.reopen()
            records = press_controls.press_all(session.page, session.log)
        finally:
            session.close()
    press = next(r for r in records if r['name'] == 'Trash')
    assert press['blocked_writes'] == [
        f'POST {site.url}/curation/projects/lib/library/photos/trash'
    ]
    assert site.writes() == []


def test_a_live_state_opened_again_is_a_new_page_in_the_same_browser_context(page, login_env):
    with Deployment({}, {'/p/lib/booted': BOOTED}, login_env) as site:
        session = live_session(page.context.browser, site)
        try:
            session.reopen()
            context, first = session.context, session.page
            first.evaluate("sessionStorage.setItem('view', 'left over')")
            session.reopen()
            assert session.context is context
            assert session.page is not first
            assert first.is_closed()
            assert session.page.evaluate("sessionStorage.getItem('view')") is None
        finally:
            session.close()


def test_the_guard_reads_the_contract_once_for_all_the_pages_of_a_run(page, monkeypatch):
    calls: list[int] = []
    real = live_views.read_only_posts.load_read_only_post_patterns
    monkeypatch.setattr(
        live_views.read_only_posts,
        'load_read_only_post_patterns',
        lambda *a, **k: calls.append(1) or real(*a, **k),
    )
    live_views.guard_patterns.cache_clear()
    log = collect_controls.PageLog(page)
    for _ in range(3):
        live_views.guard_live_page(page, 'http://127.0.0.1:9', log)
    assert calls == [1]


def test_the_session_goes_to_the_apps_own_host_and_to_no_other(page, login_env):
    elsewhere = '<main><h1>Elsewhere</h1></main>'
    with Deployment({}, {'/p/lib/other': elsewhere}, login_env) as other:
        # a cookie belongs to a host (not a port): the other deployment answers under another host name
        other_url = other.url.replace('127.0.0.1', 'localhost')
        framed = f'<main><h1>Home</h1><img src="{other_url}/p/lib/other"></main>'
        with Deployment({}, {'/p/lib/booted': framed}, login_env) as site:
            session = live_session(page.context.browser, site)
            try:
                session.reopen()
            finally:
                session.close()
    assert any(authed for _m, p, authed in site.requests if p == '/p/lib/booted')
    assert other.requests
    assert not any(authed for _m, _p, authed in other.requests)


def test_a_read_only_post_the_contract_names_is_let_through(page, login_env):
    patterns = live_views.read_only_posts.load_read_only_post_patterns()
    assert patterns, 'the contract marks no read-only POST: the guard would block previews'
    path = next(p.pattern for p in patterns).replace('[^/]+', 'x')
    assert live_views.read_only_posts.is_allowed_request('POST', path, patterns)
    assert not live_views.read_only_posts.is_allowed_request('DELETE', path, patterns)


def test_a_refused_write_is_answered_with_a_served_refusal_the_screen_shows(
    page, tmp_path, login_env
):
    with Deployment({}, {'/p/lib/shows': SHOWS_ANSWER}, login_env) as site:
        context = collect_controls.audit_context(page.context.browser, 1440)
        live_page = context.new_page()
        log = collect_controls.PageLog(live_page)
        view = live_views.states.View('shows', '/p/lib/shows', ())
        live_views.open_live(live_page, site.url, view, log)
        live_page.click('#go')
        live_page.wait_for_function("() => document.getElementById('out').textContent !== ''")
        shown = live_page.inner_text('#out')
        context.close()
    assert shown.startswith('403 ')
    assert 'not made in an audit' in shown
    assert log.blocked_writes == [f'POST {site.url}/curation/projects/lib/library/photos/trash']
    assert log.failed_requests == []
    assert site.writes() == []


# ---- the live axe summary


def test_only_serious_and_critical_axe_findings_block_and_all_are_recorded():
    live_axe = importlib.import_module('fixtures.live_axe')
    result = {
        'violations': [
            {
                'id': 'color-contrast',
                'impact': 'serious',
                'help': 'h',
                'nodes': [{'target': ['a']}],
            },
            {'id': 'region', 'impact': 'moderate', 'help': 'h', 'nodes': [{'target': ['b']}] * 9},
            {'id': 'label', 'impact': 'critical', 'help': 'h', 'nodes': [{'target': ['c']}]},
        ]
    }
    found = live_axe.summarise(result)
    assert [f['rule'] for f in found] == ['color-contrast', 'region', 'label']
    assert found[1]['node_count'] == 9 and len(found[1]['nodes']) == live_axe.NODES_PER_RULE
    assert [f['rule'] for f in live_axe.blocking(found)] == ['color-contrast', 'label']
    assert live_axe.AXE_JS.is_file(), 'axe-core is a devDependency: npm ci installs it'


# ---- the video-on-map pictures and the --screenshots-dir option

video_pictures = importlib.import_module('fixtures.video_pictures')

PLAYER_PAGE = """
<main><h1>Video</h1><div data-testid="video-marker" data-t="0" style="width:30px;height:30px"></div></main>
<script>
  const follows = %s;
  customElements.define('hlsjs-video', class extends HTMLElement {
    constructor() { super(); this._t = 0; this.duration = 6; }
    pause() {}
    get currentTime() { return this._t; }
    set currentTime(v) {
      this._t = v;
      if (follows) document.querySelector('[data-testid=video-marker]').dataset.t = String(v);
    }
  });
  document.body.append(document.createElement('hlsjs-video'));
</script>
"""


def test_the_marker_is_checked_at_start_middle_and_end_and_each_is_shot_by_video_id(page, tmp_path):
    page.set_content(PLAYER_PAGE % 'true')
    folder = tmp_path / 'private_noview'
    offsets = video_pictures.check_marker_follows_video(page, folder, 'vid-7')
    assert offsets == {'start': 0, 'middle': 0, 'end': 0}
    assert sorted(p.name for p in folder.iterdir()) == [
        'vid-7-end.png',
        'vid-7-middle.png',
        'vid-7-start.png',
    ]


def test_a_player_that_knows_its_length_is_playable_and_a_missing_or_waiting_one_is_not(page):
    page.set_content(PLAYER_PAGE % 'true')
    assert page.evaluate(video_pictures.PLAYABLE_JS) is True
    page.set_content('<main><h1>No player yet</h1></main>')
    assert page.evaluate(video_pictures.PLAYABLE_JS) is False
    page.set_content('<video></video>')  # no source: the duration is NaN
    assert page.evaluate(video_pictures.PLAYABLE_JS) is False


def test_no_picture_is_taken_without_a_screenshots_dir(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    page.set_content(PLAYER_PAGE % 'true')
    video_pictures.check_marker_follows_video(page, None, 'vid-7')
    assert list(tmp_path.iterdir()) == []


def test_a_marker_that_does_not_follow_the_video_fails(page, monkeypatch):
    monkeypatch.setattr(video_pictures, 'SEEK_WAIT_MS', 500)
    page.set_content(PLAYER_PAGE % 'false')
    with pytest.raises(PlaywrightError):
        video_pictures.check_marker_follows_video(page, None, 'vid-7')


def test_the_screenshots_dir_option_is_registered_and_empty_by_default(request, screenshots_dir):
    assert request.config.getoption('--screenshots-dir') is None
    assert screenshots_dir is None
