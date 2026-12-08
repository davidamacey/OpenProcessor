"""Views of the running-it screens, on `library/running_stub.py`: the health report, jobs,
statistics and what leaves this host. Each has a full, loading and failed state, and an empty one
where it can be; "many" is a report of 120 findings. `build()` is called by
`states.all_views()`; it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


STEP_TIMEOUT_MS = 15_000
SLUG_URL = '/p/holiday/library'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    stub_mod = load('library.running_stub')

    def served(*, hold: str | None = None, fail: bool = False, **kw: Any) -> Callable[[Any], None]:
        """The running stub, with the reads matching `hold` waiting forever or failing."""

        def run(stub: Any) -> None:
            stub_mod.serve_running(stub, **kw)
            if hold:
                stub_mod.hold_reads(stub, hold, fail=fail)

        return run

    def press(testid: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(testid).first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

        return run

    def states_of(ready: str, reads: str, **empty: Any) -> tuple[Any, ...]:
        out = [
            State('full', served(), ready),
            State('loading', served(hold=reads), None),
            State(
                'failed',
                served(hold=reads, fail=True),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
        ]
        if empty:
            out.insert(1, State('empty', served(**empty), '[data-testid=empty-state]'))
        return tuple(out)

    return [
        View(
            'library-health',
            f'{SLUG_URL}/health',
            (
                *states_of('[data-testid=finding]', r'/health_report', n_findings=0),
                State('many', served(n_findings=120), '[data-testid=finding]'),
            ),
        ),
        View(
            'library-jobs',
            f'{SLUG_URL}/jobs',
            (
                *states_of('[data-testid=queue-row]', r'/library/queues'),
                State(
                    'run-stage',
                    served(),
                    '[data-testid=queue-row]',
                    press('stage-run-places', '[data-testid=stage-dialog]'),
                ),
                State(
                    'clear-failed',
                    served(),
                    '[data-testid=queue-row]',
                    press('queue-clear-library', '[data-testid=clear-dialog]'),
                ),
            ),
        ),
        View(
            'library-statistics',
            f'{SLUG_URL}/statistics',
            states_of('[data-testid=stats-as-of]', r'/library/statistics', stats=False),
        ),
        View(
            'library-outbound',
            f'{SLUG_URL}/outbound',
            states_of('[data-testid=outbound-entry]', r'/library/outbound', n_outbound=0),
        ),
    ]
