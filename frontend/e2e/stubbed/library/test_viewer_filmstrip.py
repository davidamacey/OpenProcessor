"""The viewer's filmstrip: a tile always opens exactly the photo clicked, one click after another,
and the strip always shows the true neighbours of the open photo, in the served order."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import Page, expect
from stub_data import LIBRARY_URL, photo_id
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
TOTAL = '1,204'


def _tile(page: Page, index: int):
    """The strip tile of the photo at `index` of the served order, named by its place."""
    return page.get_by_role('button', name=f'Open photo {index + 1:,} of {TOTAL}', exact=True)


def _expect_open(page: Page, app_url: str, first: str, index: int) -> None:
    """The photo at `index` is the one the URL, the picture, the count and the strip all show."""
    image_id = photo_id(first, index)
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/photo/{image_id}', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-image')).to_have_attribute(
        'src', re.compile(rf'/library/photos/{image_id}/preview$'), timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'{index + 1} of {TOTAL}')
    current = page.locator('[data-testid="filmstrip-item"][aria-current="true"]')
    expect(current).to_have_count(1)
    expect(current).to_have_attribute('aria-label', f'Open photo {index + 1:,} of {TOTAL}')
    # the strip is the photos around it, three each way, in the served order
    for offset in range(-3, 4):
        expect(_tile(page, index + offset)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('filmstrip-item')).to_have_count(7)


def _open(stub, page, app_url, index):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    first = v.lib.months[0].key
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, index)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return first


def test_clicking_tile_after_tile_opens_exactly_the_photo_clicked(stub, page, app_url):
    first = _open(stub, page, app_url, 10)
    _expect_open(page, app_url, first, 10)
    # an edge tile, the edge of the window that makes, backwards, a middle one, and back again
    for index in (13, 16, 14, 11, 8, 10):
        _tile(page, index).click()
        _expect_open(page, app_url, first, index)


def test_two_clicks_in_a_row_end_on_the_last_one_clicked(stub, page, app_url):
    first = _open(stub, page, app_url, 10)
    _expect_open(page, app_url, first, 10)
    # no wait between the clicks: the second tile is the one the first click's strip shows
    _tile(page, 13).click()
    _tile(page, 12).click(timeout=ACTION_TIMEOUT_MS)
    _expect_open(page, app_url, first, 12)


def test_the_first_photo_has_no_tiles_before_it(stub, page, app_url):
    first = _open(stub, page, app_url, 0)
    expect(page.get_by_test_id('filmstrip-item')).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    _tile(page, 3).click()
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'4 of {TOTAL}')
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 3)}')
    _tile(page, 0).click()
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'1 of {TOTAL}')
