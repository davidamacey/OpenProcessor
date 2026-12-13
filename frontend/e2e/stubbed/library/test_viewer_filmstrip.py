"""The viewer's filmstrip: a tile always opens exactly the photo clicked, one click after another,
and the strip always shows the true neighbours of the open photo, in the served order."""

from __future__ import annotations

import re

from collections_stub import PORTUGAL_ID, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import Page, expect
from stub_data import LIBRARY_URL, Library, months, photo_id
from stub_places_search import RESULTS, TRACK_CARDS, serve_search, serve_tracks
from viewer_stub import photo_at, serve_viewer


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
        'data-src', re.compile(rf'/library/photos/{image_id}/preview$'), timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'{index + 1} of {TOTAL}')
    current = page.locator('[data-testid="filmstrip-item"][aria-current="true"]')
    expect(current).to_have_count(1)
    expect(current).to_have_attribute('aria-label', f'Open photo {index + 1:,} of {TOTAL}')
    # the strip is the photos around it, in the served order, the open one in the middle
    for offset in range(-3, 4):
        expect(_tile(page, index + offset)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _expect_full_width_and_centred(page)


def _expect_full_width_and_centred(page: Page) -> None:
    """The strip holds as many tiles as its width fits, and the open tile is within one tile of
    the middle of the strip."""
    strip = page.get_by_test_id('filmstrip')
    expect(page.get_by_test_id('filmstrip-item')).not_to_have_count(7, timeout=ACTION_TIMEOUT_MS)
    box = strip.bounding_box()
    current = page.locator('[data-testid="filmstrip-item"][aria-current="true"]').bounding_box()
    assert box and current
    tile = current['width']
    last = page.get_by_test_id('filmstrip-item').last.bounding_box()
    first = page.get_by_test_id('filmstrip-item').first.bounding_box()
    assert first and last
    # the real tiles span nearly the whole strip (a few empty slots at most at an end of the list)
    assert last['x'] + last['width'] - first['x'] > box['width'] - 2 * (tile + 8)
    middle = box['x'] + box['width'] / 2
    assert abs(current['x'] + tile / 2 - middle) <= tile + 8, (current, box)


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


def test_the_strip_is_read_a_window_at_a_time_not_a_photo_at_a_time(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    first = v.lib.months[0].key
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 10)}')
    _expect_open(page, app_url, first, 10)
    reaches = [int(q['reach'][0]) for q in v.neighbour_queries]
    # the first window, then the one the measured width asks for: never a read per tile
    assert len(reaches) <= 2, reaches
    assert 3 < max(reaches) <= 25, reaches
    opened = len(v.neighbour_queries)
    _tile(page, 12).click()
    _expect_open(page, app_url, first, 12)
    assert len(v.neighbour_queries) - opened <= 1, v.neighbour_queries[opened:]


def test_two_clicks_in_a_row_end_on_the_last_one_clicked(stub, page, app_url):
    first = _open(stub, page, app_url, 10)
    _expect_open(page, app_url, first, 10)
    # no wait between the clicks: the second tile is the one the first click's strip shows
    _tile(page, 13).click()
    _tile(page, 12).click(timeout=ACTION_TIMEOUT_MS)
    _expect_open(page, app_url, first, 12)


def test_a_search_result_opens_the_viewer_on_the_ranked_list(stub, page, app_url):
    v = serve_viewer(stub)
    serve_search(stub)
    v.lists['search:beach'] = [photo_id('2019-06', i) for i in range(RESULTS)]
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    page.get_by_test_id('search-grid').get_by_test_id('photo-tile').nth(2).click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # The search's served language travels with its words, so the viewer lists what the search listed.
    expect(page).to_have_url(
        re.compile(r'/photo/p201906-00002\?context=search&q=beach&language=en$')
    )
    # the list is the search's, not the 1,204 photos of the timeline
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'3 of {RESULTS}')
    page.keyboard.press('ArrowRight')
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'4 of {RESULTS}')
    assert v.neighbour_queries
    assert all(q['context'] == ['search'] and q['q'] == ['beach'] for q in v.neighbour_queries), (
        v.neighbour_queries
    )


def test_an_album_opens_the_viewer_on_its_own_photos(stub, page, app_url):
    v = serve_viewer(stub)
    serve_collections(stub)  # the album's own months, over the timeline the viewer serves
    album = Library(months(120, 6))
    v.lists[f'album:{PORTUGAL_ID}'] = [photo_at(album, i) for i in range(album.total)]
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/albums/{PORTUGAL_ID}')
    page.get_by_test_id('photo-tile').first.click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page).to_have_url(re.compile(rf'\?album={PORTUGAL_ID}$'))
    expect(page.get_by_test_id('viewer-position')).to_have_text('1 of 120')
    page.keyboard.press('ArrowRight')
    expect(page.get_by_test_id('viewer-position')).to_have_text('2 of 120')
    assert all(q['album'] == [PORTUGAL_ID] for q in v.neighbour_queries), v.neighbour_queries


def test_a_persons_photo_opens_the_viewer_on_that_persons_photos(stub, page, app_url):
    v = serve_viewer(stub)
    ana = serve_people(stub).person('Ana')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/people/{ana.id}')
    page.get_by_test_id('photo-tile').first.click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert v.neighbour_queries
    assert all(q['person'] == [ana.id] for q in v.neighbour_queries), v.neighbour_queries


def test_a_photo_along_a_track_opens_the_viewer_on_that_track(stub, page, app_url):
    v = serve_viewer(stub)
    serve_tracks(stub)
    track = TRACK_CARDS[0]['track_id']
    v.lists[f'track:{track}'] = ['along-1', 'along-3', 'along-4']
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/{track}')
    page.get_by_test_id('photo-along').nth(1).click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-position')).to_have_text('2 of 3')
    page.keyboard.press('ArrowRight')
    expect(page.get_by_test_id('viewer-position')).to_have_text('3 of 3')
    assert all(q['context'] == [f'track:{track}'] for q in v.neighbour_queries)


def test_recently_added_asks_for_the_added_order(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/recent')
    page.get_by_test_id('photo-tile').first.click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page).to_have_url(re.compile(r'\?order=added$'))
    assert v.neighbour_queries
    assert all(q['order'] == ['added'] for q in v.neighbour_queries), v.neighbour_queries


def test_the_first_photo_has_no_tiles_before_it(stub, page, app_url):
    first = _open(stub, page, app_url, 0)
    expect(_tile(page, 3)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(_tile(page, 0)).to_be_visible()
    # nothing is faked before the first photo: empty slots keep it in the middle
    expect(page.get_by_test_id('filmstrip-pad').first).to_be_attached()
    expect(page.locator('[data-testid="filmstrip-item"]').first).to_have_attribute(
        'aria-current', 'true'
    )
    _tile(page, 3).click()
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'4 of {TOTAL}')
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 3)}')
    _tile(page, 0).click()
    expect(page.get_by_test_id('viewer-position')).to_have_text(f'1 of {TOTAL}')
