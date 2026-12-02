"""Shared fixtures for the stubbed-backend Playwright/pytest e2e suite.

See the test audit, recommendation 5 (P1-1), and
CLAUDE.md's "Development" section.

The harness lives in ``harness/`` and is loaded as plugins below:
``server`` (browser launch args, the built app under ``vite preview``),
``stub`` (the fail-closed API stub and its defaults), ``assets`` (the app's
own files served through Playwright), ``page_log`` (timeouts and failure
dumps), ``waits`` and ``constants`` (imported by tests).

Fail-closed contract (the whole point of this harness — see the R2 finding
in the audit doc about the old scripts/playwright_*.py stubs failing
open):

  * Every request under the configured API prefix (default ``/curation``)
    is routed through ``Stub``. A path/method a test did not register via
    ``stub.on(...)`` gets a ``501`` and is recorded in ``stub.unhandled`` —
    never a silent ``200 {}``.
  * At teardown, the ``stub`` fixture asserts ``unhandled == []`` and
    that at least one request was actually handled — a prefix/route
    mismatch fails the test instead of passing on an empty page.

Stability rules (an intermittent `expect_response` timeout is a lost
action or a race, never "CI is slow"; raising a timeout hides it):

  * Run the suite as a slow runner would: `E2E_CPU_THROTTLE=4` slows every
    page 4x (CDP `Emulation.setCPUThrottlingRate`), and `taskset -c 0` pins
    the browser and pytest to one core. Run it with `E2E_APP_URL` set to a
    preview you started, `-n 2`, and repeat; one pass proves little.
  * Wait for the stub to have ANSWERED (`expect_handled`), not only for the
    browser to have sent: handlers record bodies when they answer.
  * Never mark "before/after" points by an index into `stub.handled`: a
    request sent just before the mark is recorded after it. Listen to
    `page.on("request")` from the action on.
  * After a response, the app keeps working (re-seeding state from it). A
    key pressed right after `expect_handled` can meet that, so a failure of
    the form "second action hit the first action's target" is an app race
    to fix in `src/`, as the per-box selection was.

The app under test is a real production build: ``npm run build`` once
per session, then ``vite preview`` serves the static output. The stubs
intercept in the browser, so a static build is enough — no dev server,
no SSR.
"""

from pathlib import Path

import pytest


pytest_plugins = [
    'harness.server',
    'harness.stub',
    'harness.page_log',
]


def pytest_addoption(parser):
    parser.addoption(
        '--screenshots-dir',
        default=None,
        help='write the video-on-map pictures (start, middle, end) to this folder, named by video '
        'id; for private clips, a folder nobody opens (`fixtures/video_pictures.py`)',
    )


@pytest.fixture(scope='session')
def browser_context_args(browser_context_args):
    """Dates follow the browser's locale and zone, so the suite fixes both: assertions on a date read the same on any host.

    `bypass_csp` is a test-only browser option (https://playwright.dev/python/docs/api/class-browser#browser-new-context-option-bypass-csp):
    the app's own policy (`kit.csp`, hashes only, no `unsafe-eval`) refuses what Playwright itself runs
    in the page, namely `add_script_tag` for axe-core and the string predicates of `wait_for_function`.
    The built app still ships the strict policy; `nginxEdge.test.ts` and the container smoke test
    check what is served.
    """
    return {**browser_context_args, 'locale': 'en-US', 'timezone_id': 'UTC', 'bypass_csp': True}


@pytest.fixture(scope='session')
def screenshots_dir(request):
    """The folder of `--screenshots-dir`, or None when pictures were not asked for."""
    chosen = request.config.getoption('--screenshots-dir')
    return None if chosen is None else Path(chosen)


def pytest_collection_modifyitems(items):
    """Tests listed in tests/pending_rust.txt are expected failures until their slice lands.

    The mechanism is the backend suite's (tests/pending_rust.py), loaded by path: putting tests/ on
    sys.path would shadow this suite's own ``fixtures`` package.
    """
    import importlib.util
    import sys
    from pathlib import Path

    pending_rust = sys.modules.get('pending_rust')
    if pending_rust is None:
        module_path = Path(__file__).resolve().parents[2] / 'tests' / 'pending_rust.py'
        spec = importlib.util.spec_from_file_location('pending_rust', module_path)
        pending_rust = importlib.util.module_from_spec(spec)
        sys.modules['pending_rust'] = pending_rust
        spec.loader.exec_module(pending_rust)
    pending_rust.mark_pending(items, pending_rust.read_pending())
