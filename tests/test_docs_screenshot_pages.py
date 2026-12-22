"""The docs capture opens only pages and markers the app still has, and never saves an error page as a picture."""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest


REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / 'frontend' / 'scripts'
SRC = REPO / 'frontend' / 'src'
ROUTES = SRC / 'routes'
sys.path.insert(0, str(SCRIPTS))

capture = importlib.import_module('capture_docs_screenshots')
registry = importlib.import_module('docs_screenshots.registry')
ctx_mod = importlib.import_module('docs_screenshots.ctx')

NOT_FOUND = "[data-testid='app-error']"


# -- an error page is a failure, not a picture ---------------------------------------------------------


class _Page:
    """A page that shows the elements of ``shown`` (selector fragments) and nothing else."""

    def __init__(self, shots: list[str], shown: tuple[str, ...], url: str) -> None:
        self.shots, self.shown, self.url = shots, shown, url

    def route(self, _pattern: str, handler: Any) -> None:
        self.guard = handler

    def locator(self, selector: str) -> MagicMock:
        found = [s for s in self.shown if s in selector]
        locator = MagicMock()
        locator.count.return_value = len(found)
        locator.first.inner_text.return_value = 'Page not found' if found else ''
        return locator

    def wait_for_selector(self, selector: str, **_kw: Any) -> None:
        if 'never-there' in selector:
            raise TimeoutError(selector)

    def screenshot(self, path: str, full_page: bool = False) -> None:
        assert not full_page, 'the app shell scrolls inside: a full page is blank below the window'
        self.shots.append(Path(path).stem)

    def __getattr__(self, _name: str) -> Any:
        return lambda *_a, **_k: None


def _run(
    monkeypatch: pytest.MonkeyPatch, out: Path, page: dict[str, Any], extra: list[str]
) -> tuple[int, list[str]]:
    shots: list[str] = []
    browser = MagicMock()
    browser.new_page.side_effect = lambda **_kw: _Page(
        shots, page.get('shown', ()), page.get('url', 'http://h/p/main-ws/x')
    )
    playwright = MagicMock()
    playwright.return_value.__enter__.return_value.chromium.launch.return_value = browser
    monkeypatch.setattr(capture, 'sync_playwright', playwright)
    monkeypatch.setattr(capture.signin.live_auth, 'session_cookies', lambda _base: [])
    monkeypatch.delenv('OP_API_KEY', raising=False)
    monkeypatch.setattr(capture, 'api_get', lambda _b, _p: {'projects': [{'slug': 'main-ws'}]})
    argv = ['capture', '--base-url', 'http://h', '--project', 'main-ws', '--out', str(out)]
    monkeypatch.setattr(sys, 'argv', [*argv, '--public-projects', 'main-ws', *extra])
    return int(capture.main()), shots


@pytest.mark.parametrize(
    'page',
    [
        {'shown': ("data-testid='app-error'",)},
        {'shown': ("data-testid='project-unavailable'",)},
        {'shown': ('Page not found',)},
        {'shown': ("data-testid$='-load-error'",)},
        {'url': 'http://h/login?next=/p/main-ws/x'},
    ],
    ids=['app-error', 'project-unavailable', 'library-not-found', 'load-error', 'sign-in'],
)
@pytest.mark.parametrize(
    'extra', [['--skip-routes', '--only', 'audit'], ['--only', 'dashboard']], ids=['state', 'route']
)
def test_an_error_page_fails_the_capture_and_is_not_saved(
    page: dict[str, Any],
    extra: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(registry.STATES, 'audit', lambda _p, _c: None)

    code, shots = _run(monkeypatch, tmp_path, page, extra)

    assert (code, shots) == (1, [])
    assert f"FAILED: ['{extra[-1]}']" in capsys.readouterr().out


def test_a_state_that_times_out_on_an_error_page_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(registry.STATES, 'audit', lambda p, _c: p.wait_for_selector('never-there'))

    code, _ = _run(
        monkeypatch,
        tmp_path,
        {'shown': ("data-testid='app-error'",)},
        ['--skip-routes', '--only', 'audit'],
    )

    assert code == 1
    assert 'error page' in capsys.readouterr().out


def test_a_page_whose_request_was_blocked_is_not_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It would show "the server could not be reached", which only the guard caused."""

    def writes(page: _Page, _ctx: object) -> None:
        route = MagicMock()
        route.request.method, route.request.url = 'POST', 'http://h/curation/projects/a/classes'
        route.request.post_data = '{}'
        page.guard(route)
        route.abort.assert_called_once_with()

    monkeypatch.setitem(registry.STATES, 'audit', writes)

    code, shots = _run(monkeypatch, tmp_path, {}, ['--skip-routes', '--only', 'audit'])

    assert (code, shots) == (1, [])
    assert 'POST /curation/projects/a/classes' in capsys.readouterr().out


def test_a_route_without_its_marker_fails_and_the_next_one_still_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [
        {'route': '/dashboard', 'name': 'dashboard', 'wait_for': 'never-there'},
        {'route': '/classes', 'name': 'classes', 'wait_for': 'main'},
    ]
    monkeypatch.setattr(capture, 'load_routes', lambda: rows)

    code, shots = _run(
        monkeypatch, tmp_path, {}, ['--only', 'dashboard', 'classes', '--widths', '1600']
    )

    assert (code, shots) == (1, ['classes-1600'])


# -- every address and marker is the app's -------------------------------------------------------------


def _app_routes() -> list[re.Pattern[str]]:
    """The addresses that render a page. A catch-all route is the app's not-found page."""
    out = []
    for page in ROUTES.rglob('+page.svelte'):
        parts = [p for p in page.parent.relative_to(ROUTES).parts if not p.startswith('(')]
        if any(p.startswith('[...') for p in parts):
            continue
        out.append(
            re.compile(
                ''.join('/[^/]+' if p[0] == '[' else f'/{re.escape(p)}' for p in parts) + '/?'
            )
        )
    return out


def _problem(address: str) -> str | None:
    """Why the app has no page at ``address``, or None."""
    parts = urlsplit(address)
    if not any(r.fullmatch(parts.path) for r in _app_routes()):
        return 'no such route'
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    if parts.path.endswith('/workspace') and 'view' in query:
        grammar = (SRC / 'lib/workspace/workspaceUrl.ts').read_text()
        views = re.search(r'VIEW_IDS = \[(.*?)\]', grammar, re.S)
        assert views
        if f"'{query['view']}'" not in views[1]:
            return 'no such workspace view'
    layout = ROUTES / 'p/[project]/ingest/+layout.svelte'
    if (
        parts.path.endswith('/ingest')
        and 'tab' in query
        and f'/ingest?tab={query["tab"]}' not in layout.read_text()
    ):
        return 'no such ingest tab'
    return None


def test_the_route_check_knows_a_page_from_a_retired_one() -> None:
    assert _problem('/p/a/ingest/imports/i1') is None
    assert _problem('/p/a/workspace?view=clusters') is None
    for gone in (
        '/p/a/datasets/import',
        '/p/a/clusters/3',
        '/p/a/library/nothing',
        '/p/a/workspace?view=grid',
        '/p/a/ingest?tab=bulk',
    ):
        assert _problem(gone), gone


@pytest.mark.parametrize('row', capture.load_routes(), ids=lambda r: r['name'])
def test_every_listed_route_is_a_page_of_the_app(row: dict[str, str]) -> None:
    assert _problem(capture.scoped_route(row['route'], 'main-ws')) is None


def _api(_base: str, _path: str) -> dict[str, Any]:
    """One answer with what every state looks up before it opens its page."""
    box = {'state': 'accepted'}
    item = {
        'id': 'c1',
        'import_id': 'i1',
        'status': 'completed',
        'source': {'root': '/data/source/d'},
        'state': 'finished',
        'cluster_uid': 'u1',
        'size': 14,
        'validated_count': 3,
        'bbox_norm': [0.1, 0.1, 0.9, 0.6],
        'region_boxes': [box, box, {'state': 'rejected'}],
    }
    return {'items': [item], 'crops': [{'crop_id': 'c1'}]}


@pytest.mark.parametrize('name', sorted(registry.STATES))
def test_every_page_a_state_opens_is_a_page_of_the_app(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ('ctx', 'states_core', 'states_region_embedding', 'states_ingest'):
        for attr, value in (
            ('api_get', _api),
            ('LIFE_PROJECT', 'cwlife-1-x'),
            ('BULK_RUN_PROJECT', 'cwlife-run'),
            ('BULK_FAIL_PROJECT', 'cwlife-fail'),
        ):
            monkeypatch.setattr(f'docs_screenshots.{module}.{attr}', value, raising=False)
    monkeypatch.setenv('COMBINE_JOB_ID', 'job-1')
    page = MagicMock()
    page.locator.return_value.count.return_value = 0
    page.get_by_test_id.return_value.count.return_value = 0

    registry.STATES[name](page, ctx_mod.Ctx('http://h', 'main-ws', 'imported', frozenset()))

    opened = [c.args[0].removeprefix('http://h') for c in page.goto.call_args_list]
    assert opened
    assert {a: _problem(a) for a in opened} == dict.fromkeys(opened)


def test_every_marker_the_capture_looks_for_is_in_the_app() -> None:
    """A test id the app no longer renders leaves a state waiting for nothing."""
    app = '\n'.join(p.read_text() for p in SRC.rglob('*.svelte') if '.test.' not in p.name)
    templates = [m[1] for m in re.finditer(r"""test-?id[=:]\s*["{`']+([\w-]+-)(?:\{|\$\{)""", app)]
    wanted: set[str] = set()
    for script in (SCRIPTS / 'docs_screenshots').glob('*.py'):
        text = script.read_text()
        wanted |= set(re.findall(r"data-testid='([\w-]+)'", text))
        wanted |= set(re.findall(r"get_by_test_id\('([\w-]+)'\)", text))
    for row in json.loads((SCRIPTS / 'screenshot_routes.json').read_text()):
        wanted |= set(re.findall(r"data-testid='([\w-]+)'", row['wait_for']))
    gone = {
        w
        for w in wanted
        if not re.search(rf"""["'`]{re.escape(w)}["'`]""", app)
        and not any(w.startswith(t) for t in templates)
    }

    assert wanted
    assert gone == set()
