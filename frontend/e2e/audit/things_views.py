"""Views of the Things screen, one thing's photos and "Things in this photo" in the photo's info
panel (lane L-CF3), on `library/things_stub.py`. Each state's stub shows the view full, empty,
loading (the view's own read never answers), failed (it answers a served 500), off, or with many
rows. `build()` is called by `states.all_views()`; it imports `states` at call time because
`states` imports this module.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    library_dir = str(states.E2E_DIR / 'stubbed' / 'library')
    if library_dir not in sys.path:
        sys.path.insert(0, library_dir)
    stub_mod = load('things_stub')
    viewer = load('library.viewer_stub')
    data = load('library.stub_data')
    url = data.LIBRARY_URL
    Things, item = stub_mod.Things, stub_mod.item
    empty_state, error_state = '[data-testid=empty-state]', '[data-testid=error-state]'

    def hold(stub: Any, reads: str, *, fail: bool, sentence: str) -> None:
        pattern = re.compile(reads)

        def handle(route: Any) -> None:
            if not pattern.search(route.request.url):
                route.fallback()
            elif fail:
                route.fulfill(
                    status=500,
                    content_type='application/json',
                    body=json.dumps({'detail': sentence}),
                )

        stub.page.route(f'**{stub.api_prefix}/**', handle)

    def things(t: Any = None, *, reads: str | None = None, fail: bool = False) -> Any:
        def run(stub: Any) -> None:
            stub_mod.serve_things(stub, t() if t else None)
            if reads:
                hold(stub, reads, fail=fail, sentence='Your things could not be read. Try again.')

        return run

    def many() -> Any:
        rows = [
            item(f'm-{i}', f'Thing number {i}', 'theme' if i % 2 else 'setting', 900 - i * 7)
            for i in range(120)
        ]
        rows[0] = item('m-0', 'Dogs', 'theme', 10_000, capped=True)
        return Things(items=rows, page_size=60)

    def with_state(state: str) -> Any:
        return lambda: Things(state=state, reason=stub_mod.OFF_REASON, items=[])

    status = r'/library/meanings/status$'
    photos = r'/library/meanings/[^/]+/photos(\?|$)'
    photo_path = f'{url}/photo/{data.photo_id("2024-12", 3)}'
    viewer_image = '[data-testid=viewer-image]'
    cards, groups = '[data-testid=thing-card]', '[data-testid=things-groups]'

    def in_viewer(t: Any = None, *, reads: str | None = None, fail: bool = False) -> Any:
        def run(stub: Any) -> None:
            viewer.serve_viewer(stub)
            stub_mod.serve_photo_things(stub, t() if t else Things())
            if reads:
                hold(stub, reads, fail=fail, sentence='What this photo shows could not be read.')

        return run

    panel = r'/library/photos/[^/]+/meanings$'

    def info_shows(selector: str) -> Any:
        # The panel is open at desktop width and behind its toggle at 430 px.
        def run(page: Any) -> None:
            toggle = page.get_by_test_id('viewer-info-toggle')
            toggle.wait_for(state='visible', timeout=15_000)
            page.wait_for_function(
                "() => !document.querySelector('[data-testid=viewer-info-toggle]').disabled",
                timeout=15_000,
            )
            if (toggle.get_attribute('aria-label') or '').startswith('Show'):
                toggle.click()
            page.locator(selector).first.wait_for(state='visible', timeout=15_000)

        return run

    return [
        View(
            'library-things',
            f'{url}/things',
            (
                State('full', things(), groups),
                State('empty', things(lambda: Things(items=[])), empty_state),
                State('off', things(with_state('off')), empty_state),
                State('loading', things(reads=status, fail=False), '[data-testid=things-loading]'),
                State('failed', things(reads=status, fail=True), error_state),
                State('many', things(many), cards),
            ),
        ),
        View(
            'library-thing-photos',
            f'{url}/things/m-beach?label=Beach',
            (
                State('full', things(), '[data-testid=photo-tile]'),
                State(
                    'empty',
                    things(lambda: Things(items=[item('m-beach', 'Beach', 'theme', 0)])),
                    empty_state,
                ),
                State(
                    'loading',
                    things(reads=photos, fail=False),
                    '[data-testid=thing-photos-loading]',
                ),
                State('failed', things(reads=photos, fail=True), error_state),
                State(
                    'many',
                    things(
                        lambda: Things(
                            items=[item('m-beach', 'Beach', 'theme', 10_000, capped=True)]
                        )
                    ),
                    '[data-testid=photo-tile]',
                ),
            ),
        ),
        View(
            'library-photo-things',
            photo_path,
            (
                State('full', in_viewer(), viewer_image, info_shows('[data-testid=thing-match]')),
                State(
                    'empty',
                    in_viewer(lambda: Things(recognised=False)),
                    viewer_image,
                    info_shows('[data-testid=things-none]'),
                ),
                State(
                    'loading',
                    in_viewer(reads=panel, fail=False),
                    viewer_image,
                    info_shows('[data-testid=things-in-photo] [role=status]'),
                ),
                State(
                    'failed',
                    in_viewer(reads=panel, fail=True),
                    viewer_image,
                    info_shows('[data-testid=things-failed]'),
                ),
            ),
        ),
    ]
