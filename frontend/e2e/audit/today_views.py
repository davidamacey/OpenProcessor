"""Views of today's card on the library's first screen (lane F8a), on `library/today_stub.py`: the
card full, with a quiet day, loading, failed, folded, with one suggestion and with no draft line.
`build()` is called by `states.all_views()`; it imports `states` at call time because `states`
imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    today = load('library.today_stub')
    places = load('library.stub_places_search')
    url = load('library.stub_data').LIBRARY_URL

    def served(**kw: Any) -> Callable[[Any], None]:
        return lambda stub: today.serve_today(stub, **kw)

    def held(*, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            today.serve_today(stub)
            places.hold(stub, r'/library/today$', fail=fail)

        return run

    def quiet_day(stub: Any) -> None:
        data = today.serve_today(stub)
        data.body = today.empty_body(data.memories)

    def no_draft(stub: Any) -> None:
        today.serve_today(stub).body['collecting'] = None

    def fold(page: Any) -> None:
        page.get_by_test_id('today-fold').click()
        page.locator('#today-body').wait_for(state='hidden', timeout=states.STEP_TIMEOUT_MS)

    card = '[data-testid=today-card] [data-testid=today-memory]'
    return [
        View(
            'library-today',
            url,
            (
                State('full', served(), card),
                State('one-suggestion', served(albums=1), card),
                State('no-draft', no_draft, card),
                State('empty', quiet_day, '[data-testid=today-card] [data-testid=empty-state]'),
                State('loading', held(fail=False), '[data-testid=today-loading]'),
                State(
                    'failed',
                    held(fail=True),
                    '[data-testid=today-card] [data-testid=error-state]',
                    expects_failures=True,
                ),
                State('folded', served(), card, fold),
            ),
        ),
    ]
