"""Fixtures for the "live read-only" tier — real browser, real deployment.

Unlike `e2e/stubbed/` (every `{API_PREFIX}` request answered by an
in-browser stub, never touches a real backend), this tier drives the
actual built app served by the deployment's nginx container
(`http://localhost:5184` by default, proxying `/curation` to a live
OpenProcessor backend) and checks that frontend and backend actually
agree with each other. See CLAUDE.md's "Live read-only tier" section
under "End-to-end tests (e2e/)".

Two hard safety properties, both enforced here, not by test discipline:

  1. **The whole tier is skipped unless `OP_CROPWRIGHT_LIVE_URL` is set.**
     `npm run test:e2e` (CI, and the default local command) never points
     at `e2e/live` at all, but a human could still run
     `e2e/.venv/bin/pytest e2e/live` directly — the session-scoped
     autouse `_require_live_url` fixture below skips every test in that
     case, before any browser is ever launched.
  2. **Read-only, structurally.** The `guarded_page` fixture every test
     in this tier uses routes every `**/curation/**` request through a
     handler that lets GET/HEAD through untouched and answers anything
     else with a served 403 refusal — a POST/PUT/PATCH/DELETE never
     reaches the real backend. Refusing instead of silently 200-ing is deliberate: a
     write attempt should break the UI flow that tried it (so a bug that
     makes the frontend try to write during a "read-only" flow is loud),
     not be swallowed. Every refused attempt is recorded, and the
     fixture's teardown asserts the list is empty — a test that
     triggers a write, even one the guard blocked, fails. This is the
     property `test_write_guard_smoke.py` (see its own module docstring
     for the disposable-proof runbook) exists to demonstrate; it isn't
     part of the permanent suite.

Chromium launch args: this tier overrides the stubbed tier's `--disable-gpu` (see
`browser_type_launch_args` below) because the map page needs a real WebGL2 context.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fixtures import ca_trust, live_auth, live_routes
from fixtures.busy_reads import BusyReads, known_total, urlopen_waiting
from fixtures.read_only_posts import (
    REFUSED_STATUS,
    is_allowed_request,
    is_telemetry_request,
    load_read_only_post_patterns,
    load_telemetry_post_patterns,
    load_visitor_session_post_patterns,
    refused_write_body,
)


API_PREFIX = '/curation'

# Before a browser run the stack must be steady over a window, not just answer once
# (`scripts/validation/ch4_stack_steady.py`): in strict mode (OP_GATE_STRICT=1), or with OP_LIVE_STEADY=1. The compose
# project whose containers must not restart is OP_LIVE_STEADY_PROJECT.
_STEADY_SCRIPT = (
    Path(__file__).resolve().parents[3] / 'scripts' / 'validation' / 'ch4_stack_steady.py'
)
# Failure evidence for the live tier: a trace and a picture of every failing test.
FAILURE_EVIDENCE = {'tracing': 'retain-on-failure', 'screenshot': 'only-on-failure'}


def apply_failure_evidence(option: Any) -> None:
    """Turn tracing and screenshots on for this tier unless the run already chose (pytest-playwright
    options `--tracing` and `--screenshot`, both `off` by default)."""
    for name, value in FAILURE_EVIDENCE.items():
        if getattr(option, name, None) in (None, 'off'):
            setattr(option, name, value)


RUN_STAMP_VARIABLE = 'OP_LIVE_RUN_STAMP'


def pytest_configure(config: pytest.Config) -> None:
    apply_failure_evidence(config.option)
    # one stamp a run: pytest-xdist's workers inherit the environment, so their pictures land in one folder
    os.environ.setdefault(RUN_STAMP_VARIABLE, dt.datetime.now(tz=dt.UTC).strftime('%Y%m%dT%H%M%S'))


def steady_problems(url: str) -> list[str]:
    """Why the stack at `url` is not steady, from the shared preflight; empty when it is."""
    spec = importlib.util.spec_from_file_location('ch4_stack_steady', _STEADY_SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    steady = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(steady)
    headers = _auth_headers(url)  # the health route needs a signed-in caller
    return steady.run_checks(  # type: ignore[no-any-return]
        steady.LiveApi(url, headers),
        steady.LiveApi(url, headers),
        os.environ.get('OP_LIVE_STEADY_PROJECT') or None,
    )


# e2e/live/conftest.py -> e2e/live -> e2e -> repo root.
ROOT = Path(__file__).resolve().parents[2]
# Deliberately NOT under pytest-playwright's --output dir (live-tier/): that
# plugin rmtree()s its output dir at session start, which silently deleted
# every earlier run's review screenshots.
SCREENSHOT_ROOT = ROOT / 'artifacts_local' / 'cw-live' / 'live-shots'

# Requests to `**/curation/**` pass through only when `is_allowed_request` says so (GET and HEAD,
# and a contract-marked read-only POST); everything else is aborted and recorded.
# POSTs the generated contract marks `x-op-read-only` (a preview or preflight: a read with a body
# that writes nothing, declared by the backend with `openapi_extra`) pass too; see
# `fixtures/read_only_posts.py`. Nothing is listed here by hand. A POST marked `x-op-visitor-session`
# (the share link's handshake, which opens the visitor's session the share page reads under) passes too.
_READ_ONLY_POSTS = load_read_only_post_patterns() + load_visitor_session_post_patterns()
# A POST marked `x-op-telemetry` (the view beacon) is the product's own side effect of viewing: the
# guard answers it 204 itself, so it never reaches the backend and is not an attempted write.
_TELEMETRY_POSTS = load_telemetry_post_patterns()


def _env_live_url() -> str | None:
    url = os.environ.get('OP_CROPWRIGHT_LIVE_URL')
    return url.rstrip('/') if url else None


def _origin_of(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return f'{parts.scheme}://{parts.netloc}'


def _session_token(base_url: str) -> str | None:
    """The owner's session cookie value (signed in once per run), or None with no login."""
    try:
        return live_auth.session_cookie(base_url)
    except live_auth.LiveAuthError as exc:
        raise pytest.UsageError(str(exc)) from exc


def _auth_headers(base_url: str | None = None) -> dict[str, str]:
    """What a plain HTTP read of the deployment sends: the owner's key or session. No address means the
    deployment under test."""
    target = base_url or _env_live_url() or ''
    try:
        return live_auth.sign_in_headers(target)
    except live_auth.LiveAuthError as exc:
        raise pytest.UsageError(str(exc)) from exc


@pytest.fixture(scope='session', autouse=True)
def _require_live_url() -> None:
    """Skip the entire tier, before any fixture that could touch a
    browser or network runs, unless OP_CROPWRIGHT_LIVE_URL is set.

    Session-scoped + autouse: pytest instantiates session-scoped
    fixtures before function-scoped ones (`page`, `browser`, …)
    regardless of argument order, so `pytest.skip()` here fires before
    Playwright ever launches a browser.
    """
    if _env_live_url() is None:
        pytest.skip(
            'live tier skipped: set OP_CROPWRIGHT_LIVE_URL (e.g. '
            'http://localhost:5184) to run it against a real deployment — '
            "see CLAUDE.md's 'Live read-only tier' section. Never set in "
            'CI or by `npm run test:e2e`.'
        )


@pytest.fixture(scope='session')
def live_url(_require_live_url: None) -> str:
    """The deployment base URL, preflighted against the GLOBAL
    `{API_PREFIX}/health` (never a project-scoped one — the projects
    cutover moved everything else under a project's own served prefix,
    but health and `/projects` stay global; see CLAUDE.md's "Projects —
    /p/[project] routes" section).

    Skips (doesn't error) on anything short of a clean 200 — an
    unreachable or unhealthy backend isn't this suite's bug to report.
    """
    url = _env_live_url()
    assert url is not None  # guaranteed by _require_live_url not skipping
    health_url = f'{url}{API_PREFIX}/health'
    try:
        health_req = urllib.request.Request(health_url, headers=_auth_headers(url))
        # A slow or busy answer is no reason to skip the tier; a stack that is down refuses at once.
        with urlopen_waiting(health_req, timeout=60) as resp:
            status = resp.status
    except (urllib.error.URLError, OSError) as exc:
        pytest.skip(f'live tier skipped: preflight GET {health_url} failed: {exc}')
    if status != 200:
        pytest.skip(f'live tier skipped: preflight GET {health_url} returned {status}, not 200')
    if os.environ.get('OP_GATE_STRICT') == '1' or os.environ.get('OP_LIVE_STEADY') == '1':
        problems = steady_problems(url)
        if problems:
            pytest.skip(f'live tier skipped: the stack is not steady: {problems}')
    return url


@pytest.fixture(scope='session')
def live_project(live_url: str) -> dict[str, Any]:
    """The default project's `{slug, prefix}`, read once from the GLOBAL
    `GET {API_PREFIX}/projects` — never built client-side. Every scoped
    API read in this tier uses `prefix`; every page navigation uses
    `/p/<slug>/...`. Skips if the served `default_slug` isn't present in
    the served `projects` list (shouldn't happen against a healthy
    backend, but this tier fails closed rather than guessing a prefix).
    """
    payload = global_api_get(live_url, '/projects')
    # OP_CROPWRIGHT_LIVE_PROJECT points the (read-only) tier at a project that
    # holds data when the served default is empty; it must still be a served slug.
    default_slug = os.environ.get('OP_CROPWRIGHT_LIVE_PROJECT') or payload['default_slug']
    match = next((p for p in payload['projects'] if p['slug'] == default_slug), None)
    if match is None:
        pytest.skip(
            f'live tier skipped: project {default_slug!r} not present in '
            f'GET {API_PREFIX}/projects response'
        )
    assert match is not None  # for type-checkers
    return {'slug': match['slug'], 'prefix': match['prefix']}


@pytest.fixture(scope='session')
def browser_type_launch_args(
    browser_type_launch_args: dict[str, Any], live_url: str
) -> dict[str, Any]:
    """Headless Chromium with WebGL2 for the map (MapLibre needs it): ANGLE on EGL (D-20).

    SwiftShader gave no WebGL2 on this host (wf-1d). `DISPLAY` is dropped so a stale X display
    cannot break GPU-process init. An https install with its own authority (`SSL_CERT_FILE`) is
    trusted by pinning its server key (`fixtures/ca_trust.py`): Chromium ignores that variable.
    """
    env = {k: v for k, v in os.environ.items() if k != 'DISPLAY'}
    return {
        **browser_type_launch_args,
        'args': [
            '--use-gl=angle',
            '--use-angle=gl-egl',
            *ca_trust.chromium_trust_args(os.environ, live_url),
        ],
        'env': env,
    }


@pytest.fixture(scope='session')
def browser_context_args(browser_context_args: dict[str, Any], live_url: str) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if _session_token(live_url) is not None:
        extra['storage_state'] = {'cookies': live_auth.session_cookies(live_url), 'origins': []}
    return {
        **browser_context_args,
        'viewport': {'width': 1280, 'height': 720},
        # A gate deployment with no named authority serves a self-signed certificate over https; one
        # with `SSL_CERT_FILE` is trusted through the launch args, not by ignoring every error.
        'ignore_https_errors': not os.environ.get(ca_trust.CA_VARIABLE, '').strip(),
        **extra,
    }


@pytest.fixture(scope='session')
def screenshot_run_dir() -> Path:
    """One timestamped directory per test-session run
    (`artifacts_local/cw-live/live-shots/<run-timestamp>/`), holding every
    route's full-page screenshots at both the desktop (1600x1000) and
    narrow (800x1000) viewports — captured unconditionally by
    `test_route_sweep.py`, not only on a failure.

    These are NOT a substitute for a human looking at them: per CLAUDE.md's
    "Live read-only tier" section, someone must actually open a sample of
    the saved PNGs after each run — the sweep only proves a route mounted
    without erroring, never that it looks right.
    """
    d = SCREENSHOT_ROOT / os.environ[RUN_STAMP_VARIABLE]
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope='session')
def live_region_profile(live_url: str, live_project: dict[str, Any]) -> dict[str, Any] | None:
    """The deployment's served region profile, read from the DEFAULT
    PROJECT's own scoped `{prefix}/health` `region_profile` field
    (OpenProcessor naming-w2; region profile is per-project, same as the
    frontend's `regionProfileStore` reads it — see
    `src/lib/stores/regionProfile.svelte.ts`), or None when it has none.
    Region-dependent tests read the region class / tab label from here
    rather than assuming one domain."""
    return api_get(live_url, live_project, '/health').get('region_profile')


NO_REGION_PROFILE_SKIP = (
    'the live backend serves no region profile (/health region_profile is null), '
    'so the region tab / region drain panel are correctly absent'
)


@pytest.fixture(scope='session')
def require_region_profile(live_region_profile: dict[str, Any] | None) -> dict[str, Any]:
    """Skip (never fail) a test that needs a served region profile when the
    deployment has none. Still strict when one IS served: the test body runs
    unchanged and fails on any disagreement."""
    if live_region_profile is None:
        pytest.skip(NO_REGION_PROFILE_SKIP)
    return live_region_profile


def _http_get(url: str) -> Any:
    req = urllib.request.Request(url, method='GET', headers=_auth_headers(_origin_of(url)))

    def fetch() -> Any:
        with urlopen_waiting(req, timeout=15) as resp:
            return json.loads(resp.read())

    return known_total(fetch)


def api_get(live_url: str, live_project: dict[str, Any], path: str) -> Any:
    """A plain GET against the live backend's default project scope,
    outside the browser — used by data-agreement tests to fetch the
    "expected" side of a comparison. Never anything but GET: this helper
    doesn't even have a way to send a body or a non-GET method, matching
    this tier's read-only contract. `path` is relative to the project's
    served `prefix` (e.g. `/stats/dataset`), never `{API_PREFIX}` itself —
    every non-global route lives only under a project's own prefix.
    """
    return _http_get(f'{live_url}{live_project["prefix"]}{path}')


def global_api_get(live_url: str, path: str) -> Any:
    """A plain GET against a GLOBAL (never project-scoped) route —
    `/projects`, the global `/health`, the global `/events` — relative to
    `{API_PREFIX}` itself."""
    return _http_get(f'{live_url}{API_PREFIX}{path}')


def page_path(live_project: dict[str, Any], path: str) -> str:
    """`/p/<slug><path>` for the default project — every page navigation
    in this tier goes through this, never a bare unscoped route (there is
    no unscoped alias post-cutover)."""
    return f'/p/{live_project["slug"]}{path}'


class GuardedPage:
    """Thin wrapper around a Playwright `Page` carrying the write-guard's
    recorded state, so tests can assert on it without reaching into
    fixture internals."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.write_attempts: list[tuple[str, str]] = []
        self.page_errors: list[str] = []
        self.bad_responses: list[tuple[str, int]] = []
        self.busy_reads = BusyReads()


@pytest.fixture
def guarded_page(live_url: str, page: Any) -> Any:
    """A `Page` wired with this tier's two structural guarantees:

      * every `**/curation/**` request is GET/HEAD-only (anything else
        is refused, recorded, and fails the test at teardown; a contract-marked
        `x-op-telemetry` beacon is answered 204 locally instead);
      * any `pageerror` fails the test at teardown.

    Also sets explicit navigation/action timeouts (never "load" waits or
    fixed sleeps — callers use `wait_until="domcontentloaded"` plus a
    `wait_for_selector` for a concrete element).
    """
    page.set_default_timeout(15_000)
    page.set_default_navigation_timeout(20_000)

    gp = GuardedPage(page)

    def _guard_curation(route: Any, request: Any) -> None:
        path = urllib.parse.urlsplit(request.url).path
        if is_telemetry_request(request.method, path, _TELEMETRY_POSTS):
            route.fulfill(status=204)
            return
        if not is_allowed_request(request.method, path, _READ_ONLY_POSTS):
            gp.write_attempts.append((request.method, request.url))
            route.fulfill(
                status=REFUSED_STATUS,
                content_type='application/json',
                body=refused_write_body(),
            )
            return
        route.continue_()

    page.route(f'**{API_PREFIX}/**', _guard_curation)
    page.on('pageerror', lambda exc: gp.page_errors.append(str(exc)))

    # Exposed for tests that want it directly (`guarded_page.page`,
    # `.write_attempts`, `.page_errors`) as well as every place that just
    # wants a Playwright Page (`guarded_page.page.goto(...)`).
    yield gp

    assert gp.write_attempts == [], (
        'live tier is read-only: a non-GET/HEAD request to `**/curation/**` '
        f'was attempted (and refused before reaching the backend), but must '
        f'never be attempted at all: {gp.write_attempts}'
    )
    assert gp.page_errors == [], f'page error(s) during test: {gp.page_errors}'


def route_url(live_url: str, path: str) -> str:
    return f'{live_url}{path}'


ALLOWED_4XX_5XX = {
    # (method, path-regex, status): documented reason a non-2xx response here is
    # expected UI behavior, not a bug — keep this list short and
    # explicit; a route sweep failure should default to "real bug", not
    # "add it to the allow-list".
    #
    # `/s/l/<link_id>` resumes a visit this browser opened. The sweep's browser opened none (its
    # handshake needs the link's key or its password), so the server answers its one 404
    # (src/core/auth.py `_resolve_link`, src/services/sharing/guard.py `judge_link_session`) and
    # the page shows the refusal screen the sweep then checks.
    ('GET', r'^/curation/s/[0-9a-f-]+$', 404),
}


def is_allowlisted_bad_response(method: str, path: str, status: int) -> bool:
    return any(
        m == method and code == status and re.search(pattern, path)
        for m, pattern, code in ALLOWED_4XX_5XX
    )


def int_field(payload: dict, *keys: str) -> int:
    """Walk a nested dict by key path and return an int, e.g.
    `int_field(stats, "clusters", "cluster_count")`."""
    node: Any = payload
    for k in keys:
        node = node[k]
    return int(node)


def wait_for_stable_text(
    page: Any, selector: str, settle_ms: int = 800, timeout_ms: int = 20_000
) -> None:
    """Wait until `selector`'s text content hasn't changed for
    `settle_ms`. Some values (e.g. the `/review` queue counter, when a
    URL-seeded `?region_status=` filter arrives before `GET
    {API_PREFIX}/review/tabs`'s `filter_specs` has loaded) render an
    intermediate unfiltered value before the real one lands — see
    CLAUDE.md's "Served per-tab filters" section. Polling for text
    stability (rather than hardcoding "wait for exactly N") makes tests
    robust to that transition and to a legitimate later value.
    """
    page.wait_for_function(
        """
        (args) => {
          const [selector, settleMs] = args;
          const el = document.querySelector(selector);
          if (!el) return false;
          const now = Date.now();
          const text = el.textContent;
          window.__stableTextSince = window.__stableTextSince || {};
          const rec = window.__stableTextSince[selector];
          if (!rec || rec.text !== text) {
            window.__stableTextSince[selector] = { text, since: now };
            return false;
          }
          return now - rec.since >= settleMs;
        }
        """,
        arg=[selector, settle_ms],
        timeout=timeout_ms,
        polling=100,
    )


def agrees_with_retry(
    live_url: str, live_project: dict[str, Any], path: str, keys: tuple, displayed: int
) -> tuple[bool, int, int]:
    """A live deployment can be mutated by another actor mid-test (a
    concurrent labeling smoke test is explicitly expected — see
    CLAUDE.md). Rather than a flaky hard-equal assert, fetch the
    expected value, compare; on mismatch, re-fetch once (the value may
    have moved between our first API read and the UI read) and accept
    either. Returns (ok, first_expected, second_expected).
    """
    first = int_field(api_get(live_url, live_project, path), *keys)
    if displayed == first:
        return True, first, first
    second = int_field(api_get(live_url, live_project, path), *keys)
    return displayed == second, first, second


@pytest.fixture(scope='session')
def live_app_routes(live_url: str) -> dict[str, live_routes.LiveRoute]:
    """Every route of the app (the `+page.svelte` files) with the ids a real deployment has, read
    once through its own list routes (`fixtures/live_routes.py`), keyed by the route's pattern. A
    deployment that cannot give the sweep its projects fails the run rather than sweeping nothing."""
    try:
        resolved = live_routes.resolve_live(live_url)
    except (
        OSError,
        ValueError,
        KeyError,
        live_auth.LiveAuthError,
        live_routes.LiveRoutesError,
    ) as exc:
        pytest.fail(
            f'cannot resolve the routes of the app against {live_url}: {exc}', pytrace=False
        )
    return {r.pattern: r for r in resolved}


@pytest.fixture(scope='session')
def axe_report(screenshot_run_dir: Path, worker_id: str) -> Any:
    """The axe findings of every route the sweep visits, written once at the end of the session to
    `OP_LIVE_AXE_OUT` (else `axe.json` beside the sweep's pictures): the gate's evidence file, with
    every finding of every level; only `serious` and `critical` fail a route. Each pytest-xdist worker
    writes the routes it opened to a file of its own (`axe-gw0.json`)."""
    rows: list[dict[str, Any]] = []
    yield rows
    out = Path(os.environ.get('OP_LIVE_AXE_OUT') or screenshot_run_dir / 'axe.json')
    if worker_id != 'master':
        out = out.with_stem(f'{out.stem}-{worker_id}')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'results': rows}, indent=2))


@pytest.fixture(scope='session')
def live_library(live_url: str) -> dict[str, Any]:
    """The library project the live tests that need photos or videos open: the one named by
    `OP_CROPWRIGHT_LIVE_LIBRARY_PROJECT`, else the first served library (`fixtures/live_routes.py`).
    `{slug, prefix}` as served."""
    try:
        row = live_routes.pick_project(
            global_api_get(live_url, '/projects?limit=200'),
            'library',
            os.environ.get(live_routes.LIBRARY_ENV) or None,
        )
    except live_routes.LiveRoutesError as exc:
        pytest.skip(f'live tier skipped: {exc}')
    return {'slug': row['slug'], 'prefix': row['prefix']}


@pytest.fixture(scope='session')
def live_workspace(live_url: str) -> dict[str, Any]:
    """The workspace project the route sweep opens its non-library pages on: the one named by
    `OP_CROPWRIGHT_LIVE_PROJECT`, else the first served workspace. `{slug, prefix}` as served."""
    try:
        row = live_routes.pick_project(
            global_api_get(live_url, '/projects?limit=200'),
            'workspace',
            os.environ.get(live_routes.WORKSPACE_ENV) or None,
        )
    except live_routes.LiveRoutesError as exc:
        pytest.skip(f'live tier skipped: {exc}')
    return {'slug': row['slug'], 'prefix': row['prefix']}


@pytest.fixture(scope='module')
def api(playwright: Any, live_url: str) -> Iterator[Any]:
    """Playwright's `APIRequestContext` (https://playwright.dev/python/docs/api-testing) against the
    deployment, with its login: the writes tier's way to call the API, multipart uploads included."""
    ctx = playwright.request.new_context(
        base_url=live_url, extra_http_headers=_auth_headers(live_url)
    )
    yield ctx
    ctx.dispose()
