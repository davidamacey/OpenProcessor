"""One way back on every drill-down: the BackButton sits at the top left of the page, above the
title, at 1,440 and 430 px, names the page it returns to, and returns to the list exactly where
it was left (the photo's tile in view, at the offset it had). The photo viewer's close control is
the same button in its own top bar."""

from __future__ import annotations

import re

from collections_stub import PORTUGAL_ID, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import settled_box
from people_stub import serve_people
from playwright.sync_api import Page, expect
from stub_data import LIBRARY_URL, photo_id
from stub_places_search import RESULTS, serve_search
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PEOPLE = f'{LIBRARY_URL}/people'
ALBUM_PHOTOS = 20_000


def _box(page: Page, test_id: str) -> dict:
    box = page.get_by_test_id(test_id).bounding_box()
    assert box, test_id
    return box


def _at_top_left_above_the_title(page: Page) -> None:
    """The back button is the first thing of the page header: at its left edge, above the h1."""
    back = _box(page, 'page-back')
    title = page.get_by_role('heading', level=1).bounding_box()
    header = page.locator('main header').first.bounding_box()
    assert title and header
    assert back['x'] - header['x'] <= 2, (back, header)
    assert back['y'] - header['y'] <= 2, (back, header)
    assert back['y'] + back['height'] <= title['y'] + 1, (back, title)
    assert back['x'] <= title['x'] + 1, (back, title)


def _at_top_left_of_the_viewer(page: Page) -> None:
    back = _box(page, 'viewer-close')
    bar = page.get_by_test_id('photo-viewer').bounding_box()
    assert bar
    assert back['x'] - bar['x'] <= 24, (back, bar)
    assert back['y'] - bar['y'] <= 24, (back, bar)


def _tile(page: Page, image_id: str):
    return page.locator(f'[data-testid="photo-tile"][data-image-id="{image_id}"]')


def _offset(page: Page, grid_id: str, image_id: str) -> float:
    grid = _box(page, grid_id)
    tile = _tile(page, image_id).bounding_box()
    assert tile
    return tile['y'] - grid['y']


def _scroll_album_to_a_late_month(stub, page: Page, app_url: str) -> str:
    """An album of 20,000 photos, scrolled by its scrubber to the 25th month; returns its key."""
    v = serve_viewer(stub, total=ALBUM_PHOTOS, n_months=40)
    c = serve_collections(stub, total=ALBUM_PHOTOS, n_months=40)
    for album in c.albums:
        if album['album_id'] == PORTUGAL_ID:
            album['member_count'] = ALBUM_PHOTOS
    page.goto(f'{app_url}{LIBRARY_URL}/albums/{PORTUGAL_ID}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('timeline-scrubber').focus()
    page.keyboard.press('PageDown')
    page.keyboard.press('PageDown')
    key = v.lib.months[24].key
    page.locator(f'[data-testid="photo-tile"][data-month="{key}"]').first.wait_for(
        timeout=ACTION_TIMEOUT_MS
    )
    return key


def test_album_to_a_photo_and_back_returns_to_the_same_place(stub, page, app_url):
    page.set_viewport_size(DESKTOP)
    key = _scroll_album_to_a_late_month(stub, page, app_url)
    _at_top_left_above_the_title(page)
    expect(page.get_by_test_id('page-back')).to_have_text('Albums')
    first = page.locator(f'[data-testid="photo-tile"][data-month="{key}"]').first
    opened = first.get_attribute('data-image-id')
    before = _offset(page, 'timeline-grid', opened)
    first.click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _at_top_left_of_the_viewer(page)
    page.get_by_test_id('viewer-close').click()
    expect(_tile(page, opened)).to_be_in_viewport(timeout=ACTION_TIMEOUT_MS)
    assert page.get_by_test_id('timeline-grid').evaluate('el => el.scrollTop') > 1000
    assert abs(_offset(page, 'timeline-grid', opened) - before) <= 2


def test_person_has_the_back_button_at_the_top_left_at_both_widths(stub, page, app_url):
    data = serve_people(stub)
    ana = data.person('Ana')
    for viewport in (DESKTOP, NARROW):
        page.set_viewport_size(viewport)
        page.goto(f'{app_url}{PEOPLE}/{ana.id}')
        # The loading header is replaced by the loaded one; measure the button of the loaded page.
        expect(page.get_by_role('heading', level=1)).to_have_text('Ana', timeout=ACTION_TIMEOUT_MS)
        expect(page.get_by_test_id('page-back')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
        _at_top_left_above_the_title(page)
        expect(page.get_by_test_id('page-back')).to_have_text('People')
        if viewport is NARROW:
            assert _box(page, 'page-back')['height'] >= 43.5
        page.get_by_test_id('page-back').click()
        expect(page).to_have_url(f'{app_url}{PEOPLE}', timeout=ACTION_TIMEOUT_MS)


def test_search_to_a_photo_and_back_returns_to_the_same_place(stub, page, app_url):
    v = serve_viewer(stub)
    serve_search(stub)
    v.lists['search:beach'] = [photo_id('2019-06', i) for i in range(RESULTS)]
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    results = page.get_by_test_id('search-results')
    target = photo_id('2019-06', 30)
    _tile(page, photo_id('2019-06', 0)).wait_for(timeout=ACTION_TIMEOUT_MS)
    for _ in range(40):
        if _tile(page, target).count():
            break
        results.evaluate('el => { el.scrollTop += el.clientHeight * 0.6; }')
        page.wait_for_function(
            'el => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))',
            arg=results.element_handle(),
        )
    _tile(page, target).scroll_into_view_if_needed()
    # Rows measured after the jumps above can still move the tile, and a tile that moves between the
    # press and the release takes no click.
    settled_box(page, _tile(page, target))
    _tile(page, target).click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # Where the tile stood at the click, as the app recorded it: the virtual list is still
    # settling its measured rows when the tile first comes into view, so a reading taken before
    # the click can be a row or two off the position the person opened the photo from.
    opened_at = page.evaluate(
        "JSON.parse(sessionStorage.getItem('cropwright.gridAnchor')).opened.offset"
    )
    _at_top_left_of_the_viewer(page)
    expect(page.get_by_test_id('viewer-close')).to_have_text('Search results')
    page.get_by_test_id('viewer-close').click()
    expect(page).to_have_url(re.compile(r'/library/search\?q=beach'), timeout=ACTION_TIMEOUT_MS)
    expect(_tile(page, target)).to_be_in_viewport(timeout=ACTION_TIMEOUT_MS)
    # Close puts the list where it was, then corrects to the tile once its row is laid out.
    page.wait_for_function(
        """([id, offset]) => {
            const grid = document.querySelector('[data-testid="search-results"]');
            const tile = document.querySelector(`[data-testid="photo-tile"][data-image-id="${id}"]`);
            return !!grid && !!tile && Math.abs(tile.getBoundingClientRect().y - grid.getBoundingClientRect().y - offset) <= 2;
        }""",
        arg=[target, opened_at],
        timeout=ACTION_TIMEOUT_MS,
    )
    assert page.get_by_test_id('search-results').evaluate('el => el.scrollTop') > 300
    assert abs(_offset(page, 'search-results', target) - opened_at) <= 2


def test_the_viewer_close_is_the_same_button_at_430_px(stub, page, app_url):
    serve_viewer(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _at_top_left_of_the_viewer(page)
    assert _box(page, 'viewer-close')['height'] >= 43.5
    expect(page.get_by_test_id('viewer-close')).to_have_attribute('aria-label', 'Back to Photos')
