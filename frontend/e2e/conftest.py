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

import importlib.util
import sys
from pathlib import Path

import pytest


# The skip policy (`OP_GATE_STRICT=1`: an unlisted skip is a failure): the repository's one plugin,
# `scripts/dev/gate_pytest.py`, loaded by path because this suite has its own venv and scripts/dev is no
# package. Its hooks are re-exported here, where pytest finds them by name.
_DEV = Path(__file__).resolve().parents[2] / 'scripts' / 'dev'
sys.path.insert(0, str(_DEV))
_gate_spec = importlib.util.spec_from_file_location('gate_pytest', _DEV / 'gate_pytest.py')
assert _gate_spec is not None
assert _gate_spec.loader is not None
_gate = importlib.util.module_from_spec(_gate_spec)
sys.modules['gate_pytest'] = _gate
_gate_spec.loader.exec_module(_gate)
pytest_configure = _gate.pytest_configure
pytest_make_collect_report = _gate.pytest_make_collect_report
pytest_runtest_makereport = _gate.pytest_runtest_makereport

# Temporary files, the browsers' too, go to the repository's disk and not to /tmp (scripts/dev/test_temp.py).
_temp_spec = importlib.util.spec_from_file_location('test_temp', _DEV / 'test_temp.py')
assert _temp_spec is not None
assert _temp_spec.loader is not None
_temp = importlib.util.module_from_spec(_temp_spec)
_temp_spec.loader.exec_module(_temp)
_temp.use_the_repository_disk(_DEV.parents[1])

pytest_plugins = [
    'harness.server',
    'harness.stub',
    'harness.page_log',
]


def pytest_addoption(parser):
    _gate.pytest_addoption(parser)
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
