"""Live read-only tier: every top-level route mounts against the real
deployment without erroring.

Each route in ROUTES is opened in a real browser pointed at
`OP_CROPWRIGHT_LIVE_URL` (nginx on :5184 by default, proxying `/curation` to
a live OpenProcessor backend). For each we assert:

  * no `pageerror` (guaranteed by `guarded_page`'s teardown — see
    conftest.py);
  * no `**/curation/**` response >= 400, except a documented allow-list
    entry (`is_allowlisted_bad_response`, conftest.py): only the one 404 a
    share link's resume page gets in a browser that never opened the link;
  * no literal "NaN" or "undefined" in the rendered body text — the
    classic symptom of an unmapped/undefined field leaking into a
    template;
  * every `<img>` whose bounding box intersects the 1280x720 viewport
    finishes loading (`naturalWidth > 0`) — a lazy offscreen image is
    allowed to still be pending;
  * (2026-09-24 visual-review follow-up) no horizontal page overflow at
    the narrow 800px viewport — `document.documentElement.scrollWidth <=
    window.innerWidth + 1`.

Every route also gets a full-page screenshot saved at both a desktop
(1600x1000) and a narrow (800x1000) viewport, unconditionally — not just
on failure — under `artifacts_local/cw-live/live-shots/<run-timestamp>/
<route-slug>-<width>.png` (`screenshot_run_dir`, conftest.py). These are
NOT self-checking: per CLAUDE.md's "Live read-only tier" section, a human
must actually open a sample of them after each run.

`test_every_app_route_mounts_with_real_ids` then visits every route of the app, 57 `+page.svelte`
files today, with ids read from the deployment itself (`fixtures/live_routes.py`: a photo, an album,
a person, a track, a smart album, and the config-store names); a library screen whose id cannot
be read fails, one that needs something a user does first (a combine job) is skipped with the
reason, and so is the video page, which writes when it opens: the writes tier covers it
(`test_live_video_page.py`). It also fails on a console error and on a request that failed,
which the hand-written list above does not.

This is deliberately a shallow "did it mount cleanly" sweep, not a
feature check — see test_data_agreement.py and test_deep_link.py for
tests that check the UI's numbers actually match the API's.
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import TYPE_CHECKING, Any

import pytest
from conftest import api_get, is_allowlisted_bad_response, page_path
from fixtures import host_network, live_axe, live_page, live_routes
from fixtures.wire import REGION_TAB_URL_ID
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError


if TYPE_CHECKING:
    from pathlib import Path


# Viewport widths every route is screenshotted at; height is fixed so a
# route's screenshot is comparable across runs regardless of content
# length (full_page=True still captures anything below the fold).
SCREENSHOT_VIEWPORTS: list[tuple[int, int]] = [(1600, 1000), (800, 1000)]

# True once every image intersecting the viewport has finished (loaded or
# failed); an offscreen lazy image never blocks, and neither does one inside
# content the browser never renders (a closed <details>): it still has a
# layout box, so checkVisibility() is what excludes it.
_IN_VIEWPORT_IMAGES_SETTLED = """
() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const imgs = Array.from(document.querySelectorAll('img'));
  const inViewport = imgs.filter((img) => {
    const r = img.getBoundingClientRect();
    return img.checkVisibility() && r.width > 0 && r.height > 0 && r.bottom > 0 && r.right > 0
      && r.top < vh && r.left < vw;
  });
  return inViewport.every((img) => img.complete);
}
"""

_IN_VIEWPORT_IMAGES_NOT_LOADED = """
() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  return Array.from(document.querySelectorAll('img'))
    .filter((img) => {
      const r = img.getBoundingClientRect();
      return img.checkVisibility() && r.width > 0 && r.height > 0 && r.bottom > 0 && r.right > 0
        && r.top < vh && r.left < vw;
    })
    .filter((img) => !img.complete || img.naturalWidth === 0)
    .map((img) => img.src);
}
""".strip()

# True once no line of the page reads as a bare loading placeholder. The
# review queue counter renders before its first page lands, so the ready
# selector alone let the sweep screenshot "Loading..." on every tab.
_NO_LOADING_PLACEHOLDER = r"""
() => !document.body.innerText
  .split('\n')
  .some((line) => /^\s*Loading(\.\.\.|…)\s*$/.test(line))
"""


def _route_slug(path: str) -> str:
    """`/review?tab=model_disagreements` -> `review-tab-model_disagreements`."""
    slug = re.sub(r'[^a-zA-Z0-9_]+', '-', path).strip('-').lower()
    return slug or 'root'


# The queue counter renders in the Review header whatever the queue holds ("—" when empty).
REVIEW_READY = '[data-testid="queue-counter"]'

# The Map is a Workspace view, offered only on a project whose served `GET /map` says it has
# located photos; elsewhere the Workspace opens its first view and there is no map to mount.
MAP_PATH = '/workspace?view=map'

# (path, a selector proving the route actually mounted its real content,
# not just an empty shell / loading spinner). `{region_class}` is filled
# from the deployment's served region profile; routes that need one skip
# on a deployment without it.
ROUTES: list[tuple[str, str]] = [
    ('/dashboard', 'h1:has-text("Dashboard")'),
    ('/ingest', 'h1:has-text("Ingest")'),
    ('/workspace?view=clusters', 'h1:has-text("Clusters")'),
    ('/workspace?view=clusters&class_name={region_class}', 'h1:has-text("Clusters")'),
    ('/workspace?view=gallery', '[data-testid="gallery-view"]'),
    ('/workspace?view=detections', '[data-testid="detections-view"]'),
    ('/workspace?view=review&queue=to_label', REVIEW_READY),
    ('/workspace?view=review&queue=check_machine', REVIEW_READY),
    ('/workspace?view=review&queue=disagreements', REVIEW_READY),
    ('/workspace?view=review&queue=new_class_proposals', REVIEW_READY),
    ('/workspace?view=review&queue=audit', REVIEW_READY),
    (f'/workspace?view=review&queue={REGION_TAB_URL_ID}', REVIEW_READY),
    ('/classes', 'h1:has-text("Classes")'),
    ('/export', 'h1:has-text("Export dataset")'),
    ('/train', 'h1:has-text("Train model")'),
    ('/models', '[data-testid="models-status"] span:has-text("Updated")'),
    ('/bakeoff', '[data-testid="dataset-picker"]'),
    ('/settings', 'h1:has-text("General")'),
    (MAP_PATH, '[data-testid="map-canvas"]'),
]

# The global (non-project-scoped) pages this tier also sweeps, never under `/p/<slug>/...`.
GLOBAL_ROUTES: list[tuple[str, str]] = [
    ('/projects', 'h1:has-text("Projects")'),
    ('/admin/models', '[data-testid="model-catalog"]'),
]


def _bad_responses(gp: Any) -> list[tuple[str, str, int]]:
    """Collected as (method, path, status) for every `**/curation/**`
    response >= 400 seen while this list is wired up by the caller."""
    return gp.bad_responses


def _is_busy_thumbnail(path: str, status: int, headers: dict[str, str]) -> bool:
    """A busy server's answer to a picture: 503 with ``Retry-After``. The tile asks again by itself, and
    the sweep checks the outcome: every picture on the screen must load in the end."""
    return status == 503 and 'retry-after' in headers and path.endswith('thumbnail')


def _wire_response_recorder(gp: Any) -> None:
    page = gp.page

    def _record_response(response: Any) -> None:
        url = response.url
        if '/curation/' not in url:
            return
        status = response.status
        if status < 400:
            gp.busy_reads.answered(url)
            return
        method = response.request.method
        # Strip origin + query for the allow-list match.
        bare_path = url.split('://', 1)[-1].split('/', 1)[-1]
        bare_path = '/' + bare_path.split('?')[0]
        if is_allowlisted_bad_response(method, bare_path, status):
            return
        if _is_busy_thumbnail(bare_path, status, response.headers):
            return
        if gp.busy_reads.refused(method, url, bare_path, status, response.headers):
            return
        gp.bad_responses.append((method, bare_path, status))

    page.on('response', _record_response)


@pytest.mark.parametrize(('path', 'ready_selector'), ROUTES, ids=[r[0] for r in ROUTES])
def test_route_mounts_cleanly(
    guarded_page: Any,
    live_url: str,
    live_project: dict[str, Any],
    live_region_profile: dict[str, Any] | None,
    path: str,
    ready_selector: str,
    screenshot_run_dir: Path,
) -> None:
    needs_region = '{region_class}' in path or path.endswith(f'queue={REGION_TAB_URL_ID}')
    if needs_region and live_region_profile is None:
        pytest.skip('this deployment serves no region profile')
    if path == MAP_PATH and not api_get(live_url, live_project, '/map').get('available'):
        pytest.skip('the project has no served map (no GPS photos, or a drop location policy)')
    if live_region_profile is not None:
        path = path.replace('{region_class}', live_region_profile['region_class_name'])
    gp = guarded_page
    page = gp.page

    _wire_response_recorder(gp)

    page.goto(f'{live_url}{page_path(live_project, path)}', wait_until='domcontentloaded')
    page.wait_for_selector(ready_selector, timeout=15_000)

    _assert_route_clean(gp, path, screenshot_run_dir)


def _assert_route_clean(gp: Any, path: str, screenshot_run_dir: Path) -> None:
    """Shared post-navigation assertions/screenshots for a route that has
    already been navigated to and whose ready selector has resolved —
    used by both the project-scoped sweep and the global `/projects` page
    sweep below. `path` is only used for screenshot slugging and error
    messages."""
    page = gp.page

    # Full-page screenshots at both viewports, saved unconditionally
    # (before any assertion below can fail) — see the module docstring
    # and CLAUDE.md's live-tier section: these must be visually reviewed
    # by a human, the sweep itself only proves the route mounted.
    # `wait_for_timeout` here is a deliberate, narrow exception to this
    # tier's "no fixed sleep" rule — there is no DOM condition to wait on
    # for "the post-resize reflow has settled" the way there is for a
    # fetch or an image load.
    page.wait_for_function(_NO_LOADING_PLACEHOLDER, timeout=15_000)
    default_viewport = page.viewport_size
    slug = _route_slug(path)
    narrow_overflow: bool | None = None
    for width, height in SCREENSHOT_VIEWPORTS:
        page.set_viewport_size({'width': width, 'height': height})
        page.wait_for_timeout(150)
        # Lazy thumbnails (the region gallery) otherwise land in the review
        # screenshot as blank tiles, which reads as a broken page.
        page.wait_for_function(_IN_VIEWPORT_IMAGES_SETTLED, timeout=15_000)
        page.screenshot(
            path=str(screenshot_run_dir / f'{slug}-{width}.png'),
            full_page=True,
        )
        if width == 800:
            narrow_overflow = page.evaluate(
                'document.documentElement.scrollWidth <= window.innerWidth + 1'
            )
    if default_viewport is not None:
        page.set_viewport_size(default_viewport)

    assert narrow_overflow, (
        f'{path}: horizontal page overflow at 800px '
        f'(document.documentElement.scrollWidth > window.innerWidth + 1) — '
        f'see {screenshot_run_dir / f"{slug}-800.png"}'
    )

    # Every picture on the screen loads, those a busy server refused once or twice included: the
    # wait covers the tile's own retries (`frontend/src/lib/thumbnailRetry.ts`).
    with contextlib.suppress(PlaywrightTimeoutError):
        page.wait_for_function(
            f'() => ({_IN_VIEWPORT_IMAGES_NOT_LOADED})().length === 0', timeout=25_000
        )
    broken = page.evaluate(_IN_VIEWPORT_IMAGES_NOT_LOADED)
    assert broken == [], f'{path}: in-viewport image(s) failed to load: {broken}'

    body_text = page.locator('body').inner_text()
    assert 'NaN' not in body_text, f"{path}: literal 'NaN' rendered in body text"
    assert 'undefined' not in body_text, f"{path}: literal 'undefined' rendered in body text"

    # The app asks a busy read again after its Retry-After (at most three times, `frontend/src/lib/api.ts`).
    for _ in range(100):
        if not gp.busy_reads.unanswered():
            break
        page.wait_for_timeout(200)
    assert gp.busy_reads.unanswered() == [], (
        f'{path}: the server stayed busy: {gp.busy_reads.unanswered()}'
    )
    assert gp.bad_responses == [], (
        f'{path}: unexpected >=400 {{API_PREFIX}} response(s) (not on the '
        f'allow-list): {gp.bad_responses}'
    )


@pytest.mark.parametrize(
    ('path', 'ready_selector'), GLOBAL_ROUTES, ids=[r[0] for r in GLOBAL_ROUTES]
)
def test_global_route_mounts_cleanly(
    guarded_page: Any,
    live_url: str,
    path: str,
    ready_selector: str,
    screenshot_run_dir: Path,
) -> None:
    """A global page is navigated to directly, never under `/p/<slug>/...`."""
    gp = guarded_page
    page = gp.page

    _wire_response_recorder(gp)

    page.goto(f'{live_url}{path}', wait_until='domcontentloaded')
    page.wait_for_selector(ready_selector, timeout=15_000)

    _assert_route_clean(gp, path, screenshot_run_dir)


APP_ROUTES = live_routes.sweep_routes()
AXE_WIDTHS = (1440, 430)
AXE_HEIGHT = 1000


def _record_console_and_network(gp: Any) -> tuple[list[str], list[str]]:
    """Console errors and failed requests of the page from now on; the response recorder already
    has the 4xx and 5xx."""
    console: list[str] = []
    failed: list[str] = []
    page = gp.page
    # The browser's own "Failed to load resource" line names no address; the response handler has it.
    page.on(
        'console',
        lambda m: (
            console.append(m.text)
            if m.type == 'error' and not m.text.startswith('Failed to load resource')
            else None
        ),
    )
    page.on(
        'requestfailed',
        lambda r: (
            failed.append(f'{r.method} {r.url} {r.failure}')
            if r.failure != 'net::ERR_ABORTED'
            else None
        ),
    )
    return console, failed


def _run_axe(page: Any) -> list[dict[str, Any]]:
    """axe-core at the desktop and the phone width on the screen as it stands: every finding of
    each width, tagged with it."""
    page.add_script_tag(path=str(live_axe.AXE_JS))
    found: list[dict[str, Any]] = []
    for width in AXE_WIDTHS:
        page.set_viewport_size({'width': width, 'height': AXE_HEIGHT})
        page.wait_for_function(live_axe.REFLOWED_JS, arg=width, timeout=15_000)
        found += [{'width': width, **f} for f in live_axe.summarise(page.evaluate(live_axe.RUN_JS))]
    return found


@pytest.mark.parametrize('pattern', APP_ROUTES, ids=APP_ROUTES)
def test_every_app_route_mounts_with_real_ids(
    guarded_page: Any,
    live_url: str,
    live_app_routes: dict[str, live_routes.LiveRoute],
    axe_report: list[dict[str, Any]],
    pattern: str,
    screenshot_run_dir: Path,
) -> None:
    """One browser pass per route: it mounts, logs no console error, makes no failed request, has no
    sideways scroll or broken picture at 800 px, and axe finds nothing serious or critical at 1440 and
    430 px. A redirect-only route must land under `redirects_to` and gets no axe run."""
    route = live_app_routes[pattern]
    if route.path is None:
        if route.required:
            pytest.fail(f'{pattern}: no real id: {route.reason}', pytrace=False)
        pytest.skip(f'{pattern}: {route.reason}')
    gp = guarded_page
    page = gp.page
    _wire_response_recorder(gp)
    console, failed = _record_console_and_network(gp)

    def visit() -> None:
        page.goto(f'{live_url}{route.path}', wait_until='domcontentloaded')
        if route.redirects_to:
            page.wait_for_url(lambda url: route.redirects_to in url, timeout=15_000)
        live_page.wait_for_screen(page)
        findings = [] if route.redirects_to else _run_axe(page)
        axe_report.append({'route': pattern, 'path': route.path, 'findings': findings})
        _assert_route_clean(gp, route.path, screenshot_run_dir)

        assert console == [], f'{route.path}: console error(s): {console}'
        assert failed == [], f'{route.path}: failed request(s): {failed}'
        assert live_axe.blocking(findings) == [], json.dumps(live_axe.blocking(findings), indent=2)

    def reset() -> None:
        for records in (console, failed, gp.bad_responses, gp.busy_reads):
            records.clear()

    host_network.visit_again_after_a_network_change(visit, failed, reset)
