"""Closing the viewer returns the grid to the photo, not to the top: with browser Back and with the
viewer's own close control, for the photo that was opened and for one stepped to in the viewer.

The timeline is laid out from month counts and loads months as they near the screen, so the place
is kept as the photo and its month (`$lib/library/gridAnchor`), not as a pixel offset.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import Page, expect
from stub_data import LIBRARY_URL, photo_id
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
