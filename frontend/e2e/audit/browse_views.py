"""Views of the chapter 9 browse screens (lane F9a), on `library/browse_stub.py`: the folders, the
timeline at its zoom levels and with the new filter chips, the search with its colour, size and
grouped filters and the save dialog, the new smart album with its presets, the map's "Show these
photos" and the command palette. Each view has its full, empty, loading, failed and many states
where it has them. `build()` is called by `states.all_views()`; it imports `states` at call time
because `states` imports this module.

`PENDING_SCREENS` are the routes of chapter 9 whose own lane has not built the screen: each shows
"Coming in a later update". The lane that builds one deletes its line here and adds its views.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable
from typing import Any


PENDING_SCREENS = (
    'cleanup',
    'imports',
    'rules',
    'health',
    'jobs',
    'statistics',
    'outbound',
)


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    library_dir = str(states.E2E_DIR / 'stubbed' / 'library')
    if library_dir not in sys.path:
        sys.path.insert(0, library_dir)
    stub_module = load('browse_stub')
    places = load('library.stub_places_search')
    base = load('library.stub_data').LIBRARY_URL
    wait_ms = 15_000
    everything = ('colour', 'size_min_bytes', 'size_max_bytes', 'rule', 'folder')

    def served(**kw: Any) -> Callable[[Any], None]:
        return lambda stub: stub_module.serve_browse(stub, **kw)

    def held(path_regex: str, *, fail: bool, **kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            stub_module.serve_browse(stub, **kw)
            places.hold(stub, path_regex, fail=fail)

        return run

    def press(testid: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(testid).click()
            page.locator(shows).first.wait_for(state='visible', timeout=wait_ms)

        return run

    def filters(then: Callable[[Any], None] | None = None) -> Callable[[Any], None]:
        """Opens the filters drawer where the facets are not beside the results (under 768 px),
        then runs `then`."""

        def run(page: Any) -> None:
            if page.viewport_size['width'] < 768:
                page.get_by_test_id('open-facets').click()
            page.locator('[data-testid=browse-filters]:visible').first.wait_for(
                state='visible', timeout=wait_ms
            )
            if then is not None:
                then(page)

        return run

    def press_visible(testid: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.locator(f'[data-testid={testid}]:visible').first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=wait_ms)

        return run

    def press_first(testid: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(testid).first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=wait_ms)

        return run

    def palette(typed: str | None = None, key: str = 'Control+k') -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.keyboard.press(key)
            page.get_by_test_id('palette-input').wait_for(state='visible', timeout=wait_ms)
            if typed is not None:
                page.keyboard.type(typed)

        return run

    def shortcuts(page: Any) -> None:
        page.keyboard.press('?')
        page.get_by_role('dialog', name='Keyboard shortcuts').wait_for(
            state='visible', timeout=wait_ms
        )

    rows = '[data-testid=folder-row]'
    tile = '[data-testid=photo-tile]'
    search = '[data-testid=search-screen]'
    folder_reads = r'/library/folders$'
    colour_reads = r'/library/colours$'
    preset_reads = r'/library/rules/presets$'
    filtered = f'{base}/search?q=dog&colour=red&size_min=1048576&size_max=5242880'
    grouped = '&rule=%7B%22match%22%3A%22all%22%2C%22rules%22%3A%5B%7B%22field%22%3A%22favourite%22%2C%22op%22%3A%22is%22%2C%22value%22%3Atrue%7D%5D%7D'
    many_tree = {
        '': [
            stub_module.node(f'folder-{i}', f'source/folder-{i}', 100 + i, has_children=i % 2 == 0)
            for i in range(40)
        ]
    }

    views = [
        View(
            'library-folders',
            f'{base}/folders',
            (
                State('full', served(), rows),
                State('empty', served(tree={}), '[data-testid=empty-state]'),
                State('loading', held(folder_reads, fail=False), '[data-testid=folders-loading]'),
                State(
                    'failed',
                    held(folder_reads, fail=True),
                    '[data-testid=error-state]',
                    expects_failures=True,
                ),
                State('many', served(tree=many_tree, page_size=20), '[data-testid=folders-more]'),
            ),
        ),
        View(
            'library-folders-open',
            f'{base}/folders?path=source%2Fnas',
            (State('full', served(), '[data-testid=folders-trail]'),),
        ),
        View(
            'library-photos-day',
            f'{base}?zoom=day',
            (State('full', served(), tile),),
        ),
        View(
            'library-photos-year',
            f'{base}?zoom=year',
            (State('full', served(), tile),),
        ),
        View(
            'library-photos-folder',
            f'{base}?folder=source%2Fnas%2FTrips',
            (
                State('full', served(compiled=everything), '[data-testid=filter-chip]'),
                State(
                    'not-available-yet',
                    served(),
                    '[data-testid=error-state]',
                    expects_failures=True,
                ),
            ),
        ),
        View(
            'library-search-browse',
            f'{base}/search?q=dog',
            (
                State('full', served(compiled=everything), search, filters()),
                State(
                    'loading',
                    held(colour_reads, fail=False, compiled=everything),
                    search,
                    filters(),
                ),
                State(
                    'colours-failed',
                    held(colour_reads, fail=True, compiled=everything),
                    search,
                    filters(),
                    expects_failures=True,
                ),
                State(
                    'save-dialog',
                    served(compiled=everything),
                    search,
                    press('save-search', '[data-testid=save-search-dialog]'),
                ),
                State(
                    'grouped-dialog',
                    served(compiled=everything),
                    search,
                    filters(press_visible('grouped-filter', '[data-testid=grouped-filter-dialog]')),
                ),
            ),
        ),
        View(
            'library-search-filtered',
            filtered + grouped,
            (
                State('full', served(compiled=everything), '[data-testid=filter-chip]'),
                State(
                    'not-available-yet',
                    served(),
                    '[data-testid=error-state]',
                    expects_failures=True,
                ),
            ),
        ),
        View(
            'library-smart-album-presets',
            f'{base}/smart-albums/new',
            (
                State('full', served(), '[data-testid=rule-preset]'),
                State(
                    'loading',
                    held(preset_reads, fail=False),
                    '[data-testid=rule-presets-loading]',
                ),
                State(
                    'failed',
                    held(preset_reads, fail=True),
                    '[data-testid=rule-presets-failed]',
                    expects_failures=True,
                ),
                State(
                    'chosen',
                    served(),
                    '[data-testid=rule-preset]',
                    press_first('rule-preset', '[data-testid=rule-preset-help]'),
                ),
            ),
        ),
        View(
            'library-smart-album-from-preset',
            f'{base}/smart-albums/new?preset=big_files',
            (State('full', served(), '[data-testid=rule-preset-help]'),),
        ),
        View(
            'library-places-map-timeline',
            f'{base}/places?view=map',
            (
                State(
                    'full',
                    lambda stub: (served()(stub), places.serve_map(stub)),
                    '[data-testid=map-show-photos]',
                ),
            ),
        ),
        View(
            'library-palette',
            base,
            (
                State('open', served(), tile, palette()),
                State('filtered', served(), tile, palette('large')),
                State('nothing-found', served(), tile, palette('zzzz')),
                State('shortcuts', served(), tile, shortcuts),
            ),
        ),
    ]
    pending = [
        View(
            f'library-{name}-pending',
            f'{base}/{name}',
            (State('full', served(), '[data-testid=empty-state]'),),
        )
        for name in PENDING_SCREENS
    ]
    return views + pending
