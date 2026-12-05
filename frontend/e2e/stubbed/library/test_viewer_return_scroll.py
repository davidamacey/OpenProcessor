"""Closing the viewer returns the grid to the photo, not to the top: with browser Back and with the
viewer's own close control, for the photo that was opened and for one stepped to in the viewer.

The timeline is laid out from month counts and loads months as they near the screen, so the place
is kept as the photo and its month (`$lib/library/gridAnchor`), not as a pixel offset.
"""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import Page, expect
from stub_data import LIBRARY_URL, photo_id
from stub_places_search import RESULTS, serve_search
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}


def _scroll_to_a_late_month(stub, page: Page, app_url: str) -> str:
    """A long library, scrolled by the scrubber to its 25th month; returns that month's key."""
    v = serve_viewer(stub, total=20_000, n_months=40)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('timeline-scrubber').focus()
    page.keyboard.press('PageDown')
    page.keyboard.press('PageDown')
    key = v.lib.months[24].key
    page.locator(f'[data-bucket="{key}"] h2').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.locator(f'[data-testid="photo-tile"][data-month="{key}"]').first.wait_for(
        timeout=ACTION_TIMEOUT_MS
    )
    return key


def _open_tile(page: Page, key: str, index: int) -> None:
    page.locator(f'[data-testid="photo-tile"][data-image-id="{photo_id(key, index)}"]').click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _expect_tile_in_view(page: Page, key: str, index: int) -> None:
    tile = page.locator(f'[data-testid="photo-tile"][data-image-id="{photo_id(key, index)}"]')
    expect(tile).to_be_in_viewport(timeout=ACTION_TIMEOUT_MS)
    assert page.get_by_test_id('timeline-grid').evaluate('el => el.scrollTop') > 1000


def _tile_offset(page: Page, key: str, index: int) -> float:
    tile = page.locator(f'[data-testid="photo-tile"][data-image-id="{photo_id(key, index)}"]')
    grid = page.get_by_test_id('timeline-grid').bounding_box()
    box = tile.bounding_box()
    assert grid and box
    return box['y'] - grid['y']


def test_browser_back_returns_to_the_photo_that_was_opened(stub, page, app_url):
    key = _scroll_to_a_late_month(stub, page, app_url)
    first = page.locator(f'[data-testid="photo-tile"][data-month="{key}"]').first
    opened = int(first.get_attribute('data-image-id').rsplit('-', 1)[1])
    before = _tile_offset(page, key, opened)
    _open_tile(page, key, opened)
    page.go_back()
    expect(page.get_by_test_id('timeline-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _expect_tile_in_view(page, key, opened)
    # the tile is where it was, to within the rounding of the layout
    assert abs(_tile_offset(page, key, opened) - before) <= 2


def test_the_close_control_returns_to_the_photo_that_was_opened(stub, page, app_url):
    key = _scroll_to_a_late_month(stub, page, app_url)
    first = page.locator(f'[data-testid="photo-tile"][data-month="{key}"]').first
    opened = int(first.get_attribute('data-image-id').rsplit('-', 1)[1])
    _open_tile(page, key, opened)
    page.get_by_test_id('viewer-close').click()
    expect(page.get_by_test_id('timeline-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _expect_tile_in_view(page, key, opened)


def test_back_lands_on_the_photo_stepped_to_in_the_viewer(stub, page, app_url):
    key = _scroll_to_a_late_month(stub, page, app_url)
    first = page.locator(f'[data-testid="photo-tile"][data-month="{key}"]').first
    opened = int(first.get_attribute('data-image-id').rsplit('-', 1)[1])
    _open_tile(page, key, opened)
    for _ in range(6):
        page.keyboard.press('ArrowRight')
    stepped = opened + 6
    expect(page).to_have_url(
        f'{app_url}{LIBRARY_URL}/photo/{photo_id(key, stepped)}', timeout=ACTION_TIMEOUT_MS
    )
    page.go_back()
    expect(page.get_by_test_id('timeline-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _expect_tile_in_view(page, key, stepped)


def _search_tile(page: Page, index: int):
    return page.locator(f'[data-testid="photo-tile"][data-image-id="{photo_id("2019-06", index)}"]')


def _bring_into_view(page: Page, index: int) -> None:
    """Scrolls the results until the tile is in the page: a long list draws only the rows near the
    screen, so a tile far down is not there to scroll to until the rows around it are."""
    results = page.get_by_test_id('search-results')
    for _ in range(40):
        if _search_tile(page, index).count():
            break
        results.evaluate('el => { el.scrollTop += el.clientHeight * 0.6; }')
        page.wait_for_function(
            'el => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))',
            arg=results.element_handle(),
        )
    _search_tile(page, index).scroll_into_view_if_needed()


def _open_search(stub, page: Page, app_url: str) -> None:
    """The results of a search for `beach`, which the viewer walks in the same ranked order."""
    v = serve_viewer(stub)
    serve_search(stub)
    v.lists['search:beach'] = [photo_id('2019-06', i) for i in range(RESULTS)]
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    _search_tile(page, 0).wait_for(timeout=ACTION_TIMEOUT_MS)


def _search_offset(page: Page, index: int) -> float:
    results = page.get_by_test_id('search-results').bounding_box()
    box = _search_tile(page, index).bounding_box()
    assert results and box
    return box['y'] - results['y']


def test_back_returns_the_search_results_to_the_photo_that_was_opened(stub, page, app_url):
    _open_search(stub, page, app_url)
    _bring_into_view(page, 30)
    _search_tile(page, 30).click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # Where the tile stood at the click, as the app recorded it: the virtual list is still
    # settling its measured rows when the tile first comes into view, so a reading taken before
    # the click can be a row or two off the position the person opened the photo from.
    opened_at = page.evaluate(
        "JSON.parse(sessionStorage.getItem('cropwright.gridAnchor')).opened.offset"
    )
    page.go_back()
    expect(_search_tile(page, 30)).to_be_in_viewport(timeout=ACTION_TIMEOUT_MS)
    # Back puts the list where it was, then corrects to the tile once its row is laid out.
    page.wait_for_function(
        """([id, offset]) => {
            const grid = document.querySelector('[data-testid="search-results"]');
            const tile = document.querySelector(`[data-testid="photo-tile"][data-image-id="${id}"]`);
            return !!grid && !!tile && Math.abs(tile.getBoundingClientRect().y - grid.getBoundingClientRect().y - offset) <= 2;
        }""",
        arg=[photo_id('2019-06', 30), opened_at],
        timeout=ACTION_TIMEOUT_MS,
    )
    assert page.get_by_test_id('search-results').evaluate('el => el.scrollTop') > 300
    assert abs(_search_offset(page, 30) - opened_at) <= 2


def test_the_search_results_read_on_to_a_photo_stepped_to_beyond_the_first_page(
    stub, page, app_url
):
    _open_search(stub, page, app_url)
    _bring_into_view(page, 95)
    _search_tile(page, 95).click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    for _ in range(12):
        page.keyboard.press('ArrowRight')
    expect(page).to_have_url(re.compile(r'/photo/p201906-00107\?'), timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('viewer-close').click()
    # the reload shows the first page only; it reads on until photo 107 is in the list
    expect(_search_tile(page, 107)).to_be_in_viewport(timeout=ACTION_TIMEOUT_MS)


def test_the_close_control_lands_on_the_photo_stepped_to_in_the_viewer(stub, page, app_url):
    key = _scroll_to_a_late_month(stub, page, app_url)
    first = page.locator(f'[data-testid="photo-tile"][data-month="{key}"]').first
    opened = int(first.get_attribute('data-image-id').rsplit('-', 1)[1])
    _open_tile(page, key, opened)
    for _ in range(6):
        page.keyboard.press('ArrowRight')
    stepped = opened + 6
    expect(page).to_have_url(
        f'{app_url}{LIBRARY_URL}/photo/{photo_id(key, stepped)}', timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_test_id('viewer-close').click()
    expect(page.get_by_test_id('timeline-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _expect_tile_in_view(page, key, stepped)
