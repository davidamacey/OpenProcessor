"""Views of photos that are several files (lane L-F4), on `library/bundles_stub.py`: a Live Photo
playing or unplayable, an edited photo and its original, a RAW pair, a bundle's member files and an
orphan file. `build()` is called by `states.all_views()`; it imports `states` at call time because
`states` imports this module.
"""

from __future__ import annotations

import importlib
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    timeout = states.STEP_TIMEOUT_MS
    data = load('library.stub_data')
    bundles = load('library.bundles_stub')
    image = '[data-testid=viewer-image]'

    def at(i: int) -> str:
        return f'{data.LIBRARY_URL}/photo/{data.photo_id("2024-12", i)}'

    def served(stub: Any) -> None:
        bundles.serve_bundles(stub)

    def playing(page: Any) -> None:
        page.get_by_test_id('motion-player').hover()
        page.get_by_test_id('motion-video').wait_for(state='visible', timeout=timeout)
        page.locator('[data-testid=motion-toggle][aria-pressed=true]').wait_for(
            state='visible', timeout=timeout
        )

    def unplayable(page: Any) -> None:
        page.get_by_test_id('motion-player').hover()
        page.get_by_test_id('motion-failed').wait_for(state='visible', timeout=timeout)

    def original(page: Any) -> None:
        page.get_by_test_id('version-toggle').click()
        page.get_by_text('Show edited').wait_for(state='visible', timeout=timeout)

    def info(page: Any) -> None:
        if page.viewport_size['width'] < states.VIEWER_INFO_BESIDE_PX:
            page.get_by_test_id('viewer-info-toggle').click()
        page.get_by_test_id('member-files').wait_for(state='visible', timeout=timeout)

    def files_section(page: Any) -> None:
        # The File section is the last of a long panel, below the first screen.
        info(page)
        page.get_by_test_id('member-files').scroll_into_view_if_needed(timeout=timeout)

    return [
        View(
            'library-bundles-timeline',
            data.LIBRARY_URL,
            (State('full', served, '[data-badge=live]'),),
        ),
        View(
            'library-photo-live',
            at(bundles.LIVE),
            (
                State('full', served, image),
                State('playing', served, image, playing),
            ),
        ),
        View(
            'library-photo-live-unplayable',
            at(bundles.BROKEN),
            (State('failed', served, image, unplayable),),
        ),
        View(
            'library-photo-edited',
            at(bundles.EDITED),
            (State('full', served, image), State('original', served, image, original)),
        ),
        View(
            'library-photo-raw',
            at(bundles.RAW),
            (State('full', served, image), State('files', served, image, files_section)),
        ),
        View(
            'library-photo-bundle-files',
            at(bundles.ALL),
            (State('full', served, image, info), State('files', served, image, files_section)),
        ),
        View(
            'library-photo-orphan-file',
            at(bundles.ORPHAN),
            (State('full', served, image, info), State('files', served, image, files_section)),
        ),
    ]
