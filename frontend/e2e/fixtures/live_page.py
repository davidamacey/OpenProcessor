"""Waiting for a real screen to be there, shared by the live route sweep, the live axe check and the
audit scripts in live mode.

A deployment answers slowly and keeps an event stream open, so "the network is idle" may never come:
a screen counts as shown when its main region has words (or it has a heading), then as loaded when no
skeleton and no bare "Loading" line is left. The first is required, the second and the idle wait are
bounded and only tidy up the picture.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

from playwright.sync_api import Error as PlaywrightError


MOUNT_WAIT_MS = 20_000  # a real backend, a cold cache
SETTLE_WAIT_MS = 15_000
IDLE_WAIT_MS = 5_000

MOUNTED_JS = """
() => {
  const main = document.querySelector('main, [role=main]');
  return (!!main && (main.innerText || '').trim().length > 0) || !!document.querySelector('h1');
}
"""

# No skeleton and no bare "Loading" line left: the data the screen asked for has landed.
LOADED_JS = r"""
() => !document.querySelector('[role=status][aria-label=Loading]')
  && !document.body.innerText.split('\n').some((l) => /^\s*Loading(\.\.\.|…)\s*$/.test(l))
"""


def wait_for_screen(page: Any, spent_ms: dict[str, int] | None = None) -> None:
    """Block until the screen has content; then, as far as it will, until it has finished loading.
    A screen that never shows content raises Playwright's timeout error. `spent_ms`, when given,
    gets the milliseconds of each wait (`mounted`, `loaded`, `idle`), so a slow screen shows which
    one it was."""
    spent = spent_ms if spent_ms is not None else {}
    started = time.monotonic()
    page.wait_for_function(MOUNTED_JS, timeout=MOUNT_WAIT_MS)
    spent['mounted'] = _since(started)
    started = time.monotonic()
    with contextlib.suppress(PlaywrightError):
        page.wait_for_function(LOADED_JS, timeout=SETTLE_WAIT_MS)
    spent['loaded'] = _since(started)
    started = time.monotonic()
    with contextlib.suppress(PlaywrightError):
        page.wait_for_load_state('networkidle', timeout=IDLE_WAIT_MS)
    spent['idle'] = _since(started)


def _since(started: float) -> int:
    return round((time.monotonic() - started) * 1000)
