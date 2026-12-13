"""Drilling down keeps the way back: every drill-down is a history entry, so the browser's Back
(and the page's own back link, which does the same) returns to the exact view before it: the
search with its query, the map at the centre and zoom it was left at, and the people list after
a person and one of their photos.

The scroll position a grid returns to is proved by `test_viewer_return_scroll.py` (gallery,
search results); this file covers the rest of the drill-downs and the back link.
"""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_paint
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id, serve_library
from stub_places_search import RESULTS, serve_map, serve_search
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
CANVAS = '[data-testid="places-map"] canvas.maplibregl-canvas'
PEOPLE = f'{LIBRARY_URL}/people'
# Lisbon, where the stub's one cell is; the map is opened there by the address.
MAP_ADDRESS = f'{LIBRARY_URL}/places?view=map&center=-9.2,38.75&zoom=8'  # the served cell sits at the centre, under the click


def test_search_then_a_photo_then_back_keeps_the_query_and_the_results(stub, page, app_url):
    v = serve_viewer(stub)
    serve_search(stub)
    v.lists['search:beach'] = [photo_id('2019-06', i) for i in range(RESULTS)]
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    tile = page.get_by_test_id('photo-tile').first
    tile.wait_for(timeout=ACTION_TIMEOUT_MS)
    tile.click()
    expect(page).to_have_url(re.compile(r'/library/photo/'), timeout=ACTION_TIMEOUT_MS)
    page.go_back()
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/search?q=beach', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('search-input')).to_have_value('beach')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_escape_in_the_viewer_goes_back_like_back_does(stub, page, app_url):
    v = serve_viewer(stub)
    serve_search(stub)
    v.lists['search:beach'] = [photo_id('2019-06', i) for i in range(RESULTS)]
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    page.get_by_test_id('photo-tile').first.click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/search?q=beach', timeout=ACTION_TIMEOUT_MS)


def test_the_map_is_in_the_address_and_back_from_a_cell_returns_to_that_view(stub, page, app_url):
    serve_library(stub)  # the project the address names must be in the served list
    serve_search(stub)
    serve_map(stub)
    page.set_viewport_size(DESKTOP)
    with page.expect_response(lambda r: '/map/cells' in r.url, timeout=ACTION_TIMEOUT_MS):
        page.goto(f'{app_url}{MAP_ADDRESS}')
    page.locator(CANVAS).wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)
    # the map writes where it is, without adding a history entry
    expect(page).to_have_url(
        re.compile(r'center=-9\.2%2C38\.75&zoom=8$|center=-9\.2,38\.75&zoom=8$')
    )
    before = page.url
    box = page.locator(CANVAS).bounding_box()
    page.mouse.click(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    expect(page).to_have_url(re.compile(r'/search\?bbox='), timeout=ACTION_TIMEOUT_MS)
    page.go_back()
    expect(page.locator(CANVAS)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.url == before


def test_people_then_a_person_then_a_photo_then_back_twice(stub, page, app_url):
    serve_viewer(stub)  # the photo a tile opens is read by the viewer
    data = serve_people(stub)
    ana = data.person('Ana')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PEOPLE}')
    page.get_by_test_id('person-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.locator(f'a[href$="/people/{ana.id}"]').first.click()
    expect(page).to_have_url(f'{app_url}{PEOPLE}/{ana.id}', timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('photo-tile').first.click()
    expect(page).to_have_url(re.compile(r'/library/photo/'), timeout=ACTION_TIMEOUT_MS)
    page.go_back()
    expect(page).to_have_url(f'{app_url}{PEOPLE}/{ana.id}', timeout=ACTION_TIMEOUT_MS)
    page.go_back()
    expect(page).to_have_url(f'{app_url}{PEOPLE}', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('person-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_back_link_of_a_person_steps_back_after_a_visit_and_goes_up_when_opened_directly(
    stub, page, app_url
):
    data = serve_people(stub)
    ana = data.person('Ana')
    page.set_viewport_size(DESKTOP)
    # opened directly: no page of the app before, so the link goes to the parent screen
    page.goto(f'{app_url}{PEOPLE}/{ana.id}')
    back = page.get_by_test_id('page-back')
    expect(back).to_have_attribute('aria-label', 'Back to People', timeout=ACTION_TIMEOUT_MS)
    back.click()
    expect(page).to_have_url(f'{app_url}{PEOPLE}', timeout=ACTION_TIMEOUT_MS)
    # reached from the list: the link is Back, with the list as it was left
    page.get_by_test_id('person-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.locator(f'a[href$="/people/{ana.id}"]').first.click()
    page.get_by_test_id('page-back').click()
    expect(page).to_have_url(f'{app_url}{PEOPLE}', timeout=ACTION_TIMEOUT_MS)


def test_a_persons_tabs_add_no_history_and_back_goes_to_people(stub, page, app_url):
    data = serve_people(stub)
    ana = data.person('Ana')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PEOPLE}')
    page.get_by_test_id('person-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.locator(f'a[href$="/people/{ana.id}"]').first.click()
    expect(page).to_have_url(f'{app_url}{PEOPLE}/{ana.id}', timeout=ACTION_TIMEOUT_MS)
    entries = page.evaluate('history.length')
    page.locator('[data-tab="faces"]').click()
    expect(page).to_have_url(re.compile(r'tab=faces$'), timeout=ACTION_TIMEOUT_MS)
    page.locator('[data-tab="photos"]').click()
    expect(page).to_have_url(f'{app_url}{PEOPLE}/{ana.id}', timeout=ACTION_TIMEOUT_MS)
    page.locator('[data-tab="faces"]').click()
    expect(page).to_have_url(re.compile(r'tab=faces$'), timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('history.length') == entries
    page.get_by_test_id('page-back').click()
    expect(page).to_have_url(f'{app_url}{PEOPLE}', timeout=ACTION_TIMEOUT_MS)
