"""Views of the locked folder, on the `Locked` stub of `stubbed/test_admin_locked.py`: a person with
no PIN, the folder shut and asking for it, a wrong PIN, the folder open with photos, open and
empty, with two photos picked, and the photos loading and failing after the right PIN. `build()` is
called by `states.all_views()`; it imports `states` at call time because `states` imports this
module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    admin = load('test_admin_locked')
    viewer = load('library.viewer_stub')
    running = load('library.running_stub')
    url = load('library.stub_data').LIBRARY_URL
    timeout = states.STEP_TIMEOUT_MS

    def served(
        *, n: int = 6, has_pin: bool = True, hold: str | None = None, fail: bool = False
    ) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            viewer.serve_viewer(stub)
            admin.Locked(stub, n=n, has_pin=has_pin)
            if hold:
                running.hold_reads(stub, hold, fail=fail)

        return run

    def unlock(page: Any, pin: str = admin.Locked.PIN) -> None:
        page.get_by_test_id('locked-pin').fill(pin)
        page.get_by_test_id('locked-unlock').click()

    def then(shows: str, pin: str = admin.Locked.PIN) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            unlock(page, pin)
            page.locator(shows).first.wait_for(state='visible', timeout=timeout)

        return run

    def pick_two(page: Any) -> None:
        then('[data-testid=photo-tile]')(page)
        page.get_by_test_id('photo-check').nth(0).click()
        page.get_by_test_id('photo-check').nth(1).click()
        page.locator('[data-testid=locked-bar]').wait_for(state='visible', timeout=timeout)

    shut = '[data-testid=locked-shut]'
    photos = '/library/locked/photos'
    locked_states = (
        State('no-pin', served(has_pin=False), '[data-testid=locked-no-pin]'),
        State('shut', served(), shut),
        State(
            'wrong-pin',
            served(),
            shut,
            then('[data-testid=locked-error]', '000000'),
            refusals=(403,),
        ),
        State('open', served(), shut, then('[data-testid=photo-tile]')),
        State('empty', served(n=0), shut, then('[data-testid=empty-state]')),
        State('selected', served(), shut, pick_two),
        State('loading', served(hold=photos), shut, then('[data-testid=locked-loading]')),
        State(
            'failed',
            served(hold=photos, fail=True),
            shut,
            then('[data-testid=error-state]'),
            expects_failures=True,
        ),
    )
    return [View('library-locked', f'{url}/locked', locked_states)]
