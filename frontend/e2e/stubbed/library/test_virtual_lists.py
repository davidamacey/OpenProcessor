"""A long list draws only the rows near the screen: 2,000 search results keep the page to a few
dozen tiles however far the person scrolls, the next pages are read by scrolling alone, Back
returns to the same place with the rows already there, and Page Down walks the items."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import Page, expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import serve_places, serve_search


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
TOTAL = 2_000
PAGE = 100
# A screen of justified rows holds about 40 tiles; the buffer around it a few dozen more.
MAX_TILES = 150


def _open(stub, page: Page, app_url: str, viewport=DESKTOP) -> dict:
    serve_library(stub)
    serve_places(stub)
    seen = serve_search(stub, total=TOTAL, page_size=PAGE)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return seen


def _tiles(page: Page) -> int:
    return page.get_by_test_id('photo-tile').count()


def _scroll_to(page: Page, top: int | None) -> None:
    """Scrolls the results to `top` (the end when None) and waits for the scroller to take it."""
    page.get_by_test_id('search-results').evaluate(
        '(el, top) => { el.scrollTop = top ?? el.scrollHeight; }', top
    )
    page.wait_for_function(
        'el => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))',
        arg=page.get_by_test_id('search-results').element_handle(),
    )


def _scroll_to_the_end(page: Page, seen: dict) -> int:
    """Scrolls to the end until every page is read, waiting for the feed to say it is not busy
    after each step; returns the most tiles the page held at once."""
    feed = page.get_by_role('feed')
    most = _tiles(page)
    for _ in range(TOTAL // PAGE * 3):
        _scroll_to(page, None)
        expect(feed).to_have_attribute('aria-busy', 'false', timeout=ACTION_TIMEOUT_MS)
        most = max(most, _tiles(page))
        if len(seen['search']) >= TOTAL // PAGE:
            return most
    raise AssertionError(f'only {len(seen["search"])} pages were read')


def test_two_thousand_results_keep_the_page_small_and_read_their_pages_by_scrolling(
    stub, page, app_url
):
    seen = _open(stub, page, app_url)
    assert 0 < _tiles(page) <= MAX_TILES, _tiles(page)
    most = _scroll_to_the_end(page, seen)
    # Every page was read by scrolling alone, and the page never held more than a window of tiles.
    assert 0 < most <= MAX_TILES, most
    assert most < TOTAL
    feed = page.get_by_role('feed', name='Search results')
    last = feed.locator('[role="article"]').last
    # The rows laid out after the last page keep the end moving: scroll until it is reached.
    for _ in range(20):
        _scroll_to(page, None)
        if last.get_attribute('aria-posinset') == str(TOTAL):
            break
    expect(last).to_have_attribute('aria-posinset', str(TOTAL), timeout=ACTION_TIMEOUT_MS)
    expect(last).to_have_attribute('aria-setsize', str(TOTAL))


def test_the_same_on_a_phone(stub, page, app_url):
    seen = _open(stub, page, app_url, NARROW)
    most = _scroll_to_the_end(page, seen)
    assert 0 < most <= MAX_TILES, most


def test_back_returns_to_the_same_place_with_the_rows_already_there(stub, page, app_url):
    seen = _open(stub, page, app_url)
    for _ in range(4):
        _scroll_to(page, None)
        expect(page.get_by_role('feed')).to_have_attribute(
            'aria-busy', 'false', timeout=ACTION_TIMEOUT_MS
        )
    _scroll_to(page, 6000)
    page.wait_for_function(
        'el => el.scrollTop >= 5900', arg=page.get_by_test_id('search-results').element_handle()
    )
    before = len(seen['search'])
    page.get_by_role('link', name='Places').first.click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Places')
    page.go_back()
    # No skeleton and no wait for a page: the kept rows and the place are there at once.
    expect(page.get_by_test_id('search-loading')).to_have_count(0)
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        'el => el.scrollTop >= 5900', arg=page.get_by_test_id('search-results').element_handle()
    )
    assert 0 < _tiles(page) <= MAX_TILES
    # Only the first page is read again behind the kept rows; the later pages are not.
    assert len(seen['search']) <= before + 1, (before, len(seen['search']))


def test_page_down_and_page_up_move_the_focus_between_items(stub, page, app_url):
    _open(stub, page, app_url)
    tiles = page.get_by_test_id('photo-tile')
    tiles.nth(3).focus()
    first = tiles.nth(3).get_attribute('data-image-id')
    page.keyboard.press('PageDown')
    expect(page.locator(':focus')).not_to_have_attribute('data-image-id', first)
    after = page.locator(':focus').get_attribute('data-image-id')
    assert after is not None and after > first
    page.keyboard.press('PageUp')
    expect(page.locator(':focus')).to_have_attribute('data-image-id', first)
