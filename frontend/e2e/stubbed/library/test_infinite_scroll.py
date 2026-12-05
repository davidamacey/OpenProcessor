"""Scrolling is the only act a long list needs: the next served page is read as the end nears, with
nothing to press, and a long timeline keeps only the screen's worth of tiles in the page."""

from __future__ import annotations

import re

from collections_stub import serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
# PhotoGrid draws at most this many tiles at once; a timeline of 1,000 never needs more.
MAX_TILES = 600


def _with_albums(stub, total, n_months):
    # The collection stubs serve the library as well; the test leaves for the Albums screen.
    return serve_collections(stub, total=total, n_months=n_months).lib


def _scroll_through(page, grid) -> int:
    """Scrolls the grid to the bottom a screen at a time, returning the most tiles the page held
    at once. Waits for the scroller to settle at each step, never for a fixed time."""
    most = 0
    while True:
        done = page.evaluate(
            """el => {
              const before = el.scrollTop;
              el.scrollTop = before + el.clientHeight * 0.8;
              return el.scrollTop === before || el.scrollTop + el.clientHeight >= el.scrollHeight - 2;
            }""",
            grid.element_handle(),
        )
        page.wait_for_function(
            'el => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))',
            arg=grid.element_handle(),
        )
        most = max(most, page.get_by_test_id('photo-tile').count())
        if done:
            return most


def _open_timeline(stub, page, app_url, viewport, serve=serve_library):
    lib = serve(stub, total=1_000, n_months=20)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return lib, page.get_by_test_id('timeline-grid')


def test_a_timeline_of_a_thousand_photos_loads_by_scrolling_and_keeps_the_page_small(
    stub, page, app_url
):
    lib, grid = _open_timeline(stub, page, app_url, DESKTOP)
    first_screen = {q['bucket'][0] for q in lib.photo_requests}
    assert len(first_screen) < len(lib.months), first_screen
    most = _scroll_through(page, grid)
    page.wait_for_load_state('networkidle')
    asked = {q['bucket'][0] for q in lib.photo_requests}
    # Scrolling alone read every month, and nothing in the page asked to be pressed.
    assert asked == {m.key for m in lib.months}, sorted(asked)
    assert not page.get_by_role('button', name=re.compile(r'show more|load more', re.I)).count()
    assert 0 < most <= MAX_TILES, most
    assert most < lib.total
    expect(page.locator(f'[data-bucket="{lib.months[-1].key}"]')).to_be_visible()


def test_the_same_on_a_phone(stub, page, app_url):
    lib, grid = _open_timeline(stub, page, app_url, NARROW)
    most = _scroll_through(page, grid)
    page.wait_for_load_state('networkidle')
    assert {q['bucket'][0] for q in lib.photo_requests} == {m.key for m in lib.months}
    assert 0 < most <= MAX_TILES, most


def test_the_last_visit_comes_back_at_once_while_the_months_are_read_again(stub, page, app_url):
    _lib, grid = _open_timeline(stub, page, app_url, DESKTOP, serve=_with_albums)
    page.evaluate('el => { el.scrollTop = 3000; }', grid.element_handle())
    page.wait_for_function('el => el.scrollTop >= 2900', arg=grid.element_handle())
    page.get_by_role('link', name='Albums').first.click()
    expect(page.get_by_role('heading', level=1)).to_have_text(re.compile('Albums'))
    page.go_back()
    grid = page.get_by_test_id('timeline-grid')
    # No skeleton: the months and tiles of the last visit are there, and so is the scroll.
    expect(page.get_by_test_id('timeline-loading')).to_have_count(0)
    page.wait_for_function('el => el.scrollTop >= 2900', arg=grid.element_handle())
    expect(page.get_by_test_id('photo-tile').first).to_be_visible()
