"""Views of the trash's Videos and Tracks tabs (lane L-V4), on `library/collections_stub.py`.
The page opens on Photos; each state's reveal presses the tab and waits for what the state shows.
Only the tab's own read waits or fails, so the Photos tab still loads first. `build()` is called by
`states.all_views()`; it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from typing import Any


STEP_TIMEOUT_MS = 15_000


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    collections = load('library.collections_stub')
    url = load('library.stub_data').LIBRARY_URL
    photos = '[data-testid=trash-grid]'

    def served(attr: str | None = None, *, hold: str | None = None, fail: bool = False) -> Any:
        """The collections stub, with the `attr` list emptied or the tab's read held or failed."""

        def run(stub: Any) -> None:
            c = collections.serve_collections(stub)
            if attr:
                getattr(c, attr).clear()
            if hold:
                pattern = re.compile(hold)

                def handle(route: Any) -> None:
                    if not pattern.search(route.request.url):
                        route.fallback()
                    elif fail:
                        route.fulfill(
                            status=500,
                            content_type='application/json',
                            body=json.dumps({'detail': 'The list could not be read.'}),
                        )

                stub.page.route(f'**{stub.api_prefix}/**', handle)

        return run

    def tab_states(kind: str, attr: str) -> tuple[Any, ...]:
        reads = rf'/library/trash\?.*kind={kind}'

        def reveal(shows: str) -> Callable[[Any], None]:
            def run(page: Any) -> None:
                # Below the tab breakpoint a strip that overflows is one native select.
                picker = page.get_by_test_id('tabs-select')
                if picker.count():
                    picker.select_option(kind)
                else:
                    page.locator(f'[data-tab={kind}]').click()
                page.locator(shows).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

            return run

        return (
            State('full', served(), photos, reveal('[data-testid=trash-media-list]')),
            State('empty', served(attr), photos, reveal('[data-testid=empty-state]')),
            State('loading', served(hold=reads), photos, reveal('[data-testid=trash-loading]')),
            State(
                'failed',
                served(hold=reads, fail=True),
                photos,
                reveal('[data-testid=error-state]'),
                expects_failures=True,
            ),
        )

    return [
        View('library-trash-videos', f'{url}/trash', tab_states('video', 'trash_videos')),
        View('library-trash-tracks', f'{url}/trash', tab_states('track', 'trash_tracks')),
    ]
