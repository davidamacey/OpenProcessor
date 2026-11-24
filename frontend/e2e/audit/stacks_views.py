"""Views of the stack and culling screens (lane L-BF2), on `library/stacks_stub.py`: the stack
list, one stack, culling, the culling settings drawer, the duplicate dialog of a stack, and the
Photos list with its stack sizes and switches. Each has a full, empty (where it can be), loading
and failed state; "many" is the 75-stack list. `build()` is called by `states.all_views()`; it
imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from typing import Any


STEP_TIMEOUT_MS = 15_000
SLUG_URL = '/p/holiday/library'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    stub_mod = load('library.stacks_stub')
    first = stub_mod.group_id(0)

    def served(*, hold: str | None = None, fail: bool = False, **kw: Any) -> Callable[[Any], None]:
        """The stacks stub, with the reads matching `hold` waiting forever or failing."""

        def run(stub: Any) -> None:
            stub_mod.serve_stacks(stub, **kw)
            if hold:
                pattern = re.compile(hold)

                def handle(route: Any) -> None:
                    if not pattern.search(route.request.url):
                        route.fallback()
                    elif fail:
                        route.fulfill(
                            status=500,
                            content_type='application/json',
                            body=json.dumps({'detail': 'The list could not be read. Try again.'}),
                        )

                stub.page.route(f'**{stub.api_prefix}/**', handle)

        return run

    def press(testid: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(testid).click()
            page.locator(shows).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

        return run

    def states_of(ready: str, reads: str, **empty: Any) -> tuple[Any, ...]:
        out = [
            State('full', served(), ready),
            State('loading', served(hold=reads), None),
            State('failed', served(hold=reads, fail=True), None, expects_failures=True),
        ]
        if empty:
            out.insert(1, State('empty', served(**empty), '[data-testid=empty-state]'))
        return tuple(out)

    return [
        View(
            'library-stacks',
            f'{SLUG_URL}/stacks',
            (
                *states_of('[data-testid=stack-card]', r'/library/stacks\?', n_stacks=0),
                State('many', served(n_stacks=75), '[data-testid=stack-card]'),
            ),
        ),
        View(
            'library-stack',
            f'{SLUG_URL}/stacks/{first}',
            (
                *states_of('[data-testid=stack-member]', rf'/library/stacks/{first}$'),
                State(
                    'duplicate-dialog',
                    served(),
                    '[data-testid=stack-member]',
                    press('change-members', '[data-testid=near-dup-group-modal]'),
                ),
            ),
        ),
        View(
            'library-culling',
            f'{SLUG_URL}/stacks/culling',
            (
                *states_of(
                    '[data-testid=culling-suggestion]',
                    r'/library/culling/suggestions',
                    n_suggestions=0,
                ),
                State(
                    'settings',
                    served(),
                    '[data-testid=culling-suggestion]',
                    press('culling-settings', '[data-testid=culling-profile]'),
                ),
                State(
                    'counted',
                    served(),
                    '[data-testid=culling-suggestion]',
                    press('culling-apply', '[data-testid=culling-preview]'),
                ),
            ),
        ),
        View(
            'library-photos-stacked',
            SLUG_URL,
            (State('full', served(), '[data-testid=stack-badge]'),),
        ),
    ]
