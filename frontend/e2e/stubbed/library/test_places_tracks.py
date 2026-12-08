"""Places, the map and the GPS tracks: the place drill-down in the address, the map of located
photos, the track list, and one track with a time slider that moves a marker along the served
points and photo pins that open the viewer. Axe runs on every view at both widths. Everything is
answered by the stub (`stub_places_search.py`); the basemap tiles are answered by the browser's
own routing, never by a public server."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import scroll_to_end, wait_for_paint
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import (
    BELEM,
    SERVER_FAILURE,
    TRACK_ID,
    hold,
    serve_map,
    serve_places,
    serve_search,
    serve_tracks,
)


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PLACES = f'{LIBRARY_URL}/places'
TRACK = f'{LIBRARY_URL}/tracks/{TRACK_ID}'
# A photo opened from the track opens in the track's own list, so the viewer steps along it.
IN_TRACK = rf'\?context=track%3A{TRACK_ID}$'
CANVAS = '[data-testid="places-map"] canvas.maplibregl-canvas'
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _go(stub, page, app_url, path, viewport=DESKTOP):
    serve_library(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')


def _places(stub, page, app_url, query='', viewport=DESKTOP, **serve):
    seen = serve_places(stub, **serve)
    serve_search(stub)
    _go(stub, page, app_url, f'{PLACES}{query}', viewport)
    expect(page.get_by_test_id('places-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return seen


def _track(stub, page, app_url, viewport=DESKTOP, **serve):
    cursors = serve_tracks(stub, **serve)
    serve_map(stub)
    _go(stub, page, app_url, TRACK, viewport)
    return cursors


def _marker(page):
    return page.get_by_test_id('track-marker')


def _cards(page):
    return page.get_by_test_id('place-card')


# ----------------------------------------------------------------- places


def test_places_open_on_countries_with_the_served_counts(stub, page, app_url):
    seen = _places(stub, page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Places')
    expect(_cards(page)).to_have_count(3)
    portugal = _cards(page).filter(has_text='Portugal')
    expect(portugal).to_contain_text('1,200 photos')
    expect(page.get_by_text('3 countries')).to_be_visible()
    assert seen[0]['level'] == ['country'] and 'parent' not in seen[0]


def test_a_country_opens_its_regions_and_the_trail_is_in_the_address(stub, page, app_url):
    seen = _places(stub, page, app_url)
    _cards(page).filter(has_text='Portugal').get_by_test_id('place-open').click()
    expect(page).to_have_url(re.compile(r'places\?in=country%3APT~Portugal$'))
    expect(_cards(page)).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    expect(_cards(page).filter(has_text='Porto')).to_be_visible()
    trail = page.get_by_test_id('places-trail')
    expect(trail.locator('[aria-current=page]')).to_have_text('Portugal')
    assert seen[-1]['level'] == ['admin1'] and seen[-1]['parent'] == ['country:PT']
    trail.get_by_role('link', name='All places').click()
    expect(_cards(page)).to_have_count(3)
    expect(page.get_by_test_id('places-trail')).to_have_count(0)


def test_a_trail_in_the_address_opens_straight_at_that_place(stub, page, app_url):
    seen = _places(stub, page, app_url, '?in=country%3APT~Portugal&in=admin1%3APT.14~Lisbon')
    expect(_cards(page)).to_have_count(3)
    assert seen[-1]['level'] == ['locality'] and seen[-1]['parent'] == ['admin1:PT.14']
    expect(page.get_by_test_id('places-trail')).to_contain_text('Lisbon')


def test_a_town_opens_its_photos_and_has_no_places_inside(stub, page, app_url):
    _places(stub, page, app_url, '?in=country%3APT~Portugal&in=admin1%3APT.14~Lisbon')
    assert page.get_by_test_id('place-photos').count() == 0
    cascais = _cards(page).filter(has_text='Cascais')
    expect(cascais.get_by_test_id('place-open').locator('img')).to_have_count(0)
    cascais.get_by_test_id('place-open').click()
    expect(page).to_have_url(re.compile(rf'{LIBRARY_URL}/search\?place=locality%3A2267094$'))
    # a filter-only search lists the photos the place holds (no words, so no echo line)
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('search-echo')).to_have_count(0)


def test_a_card_is_one_link_and_a_place_with_places_inside_offers_its_photos_on_its_page(
    stub, page, app_url
):
    _places(stub, page, app_url)
    cards = _cards(page)
    expect(cards.first).to_have_attribute('href', re.compile(r'places\?in='))
    for i in range(cards.count()):
        assert cards.nth(i).get_by_role('link').count() == 0
        assert cards.nth(i).evaluate('(el) => el.querySelectorAll("a").length') == 0
    expect(page.get_by_test_id('place-photos')).to_have_count(0)
    cards.filter(has_text='Spain').click()
    expect(page.get_by_test_id('places-trail')).to_contain_text('Spain')
    page.get_by_test_id('place-trail-photos').click()
    expect(page).to_have_url(re.compile(r'search\?place=country%3AES$'))


def test_the_landmarks_of_a_place_are_a_second_list_that_opens_photos(stub, page, app_url):
    seen = _places(stub, page, app_url, '?in=country%3APT~Portugal')
    page.get_by_role('radio', name='Landmarks').click()
    expect(page).to_have_url(re.compile(r'places\?in=country%3APT~Portugal&list=landmarks$'))
    expect(_cards(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    assert seen[-1]['level'] == ['point'] and seen[-1]['parent'] == ['country:PT']
    expect(page.get_by_text('2 landmarks')).to_be_visible()
    belem = _cards(page).filter(has_text='Belem Tower')
    expect(belem).to_contain_text('40 photos')
    expect(belem).to_have_attribute('aria-label', re.compile(r'^Show photos in Belem Tower'))
    belem.get_by_test_id('place-open').click()
    expect(page).to_have_url(re.compile(rf'{LIBRARY_URL}/search\?place=point%3A08f2a1c9'))
    assert BELEM[0].replace(':', '%3A') in page.url


def test_the_landmark_list_goes_back_to_the_areas_of_the_same_place(stub, page, app_url):
    seen = _places(stub, page, app_url, '?in=country%3APT~Portugal&list=landmarks')
    expect(page.get_by_role('radio', name='Landmarks')).to_be_checked()
    page.get_by_role('radio', name='By area').click()
    expect(page).to_have_url(re.compile(r'places\?in=country%3APT~Portugal$'))
    expect(_cards(page)).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    assert seen[-1]['level'] == ['admin1']


def test_a_place_with_no_landmarks_says_so_and_goes_back_to_its_areas(stub, page, app_url):
    serve_places(stub)
    serve_search(stub)
    _go(stub, page, app_url, f'{PLACES}?in=country%3AES~Spain&list=landmarks')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No landmarks here')
    page.get_by_test_id('places-show-areas').click()
    expect(_cards(page).filter(has_text='Madrid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_more_places_load_by_scrolling(stub, page, app_url):
    seen = _places(stub, page, app_url, page_size=2, countries=5)
    scroll_to_end(page, 'places-more')
    expect(_cards(page)).to_have_count(5, timeout=ACTION_TIMEOUT_MS)
    assert [q['cursor'] for q in seen if 'cursor' in q] == [['2'], ['4']]


def test_no_places_says_why_and_offers_the_photos(stub, page, app_url):
    stub.on(
        'GET',
        r'/library/places$',
        {
            'next_cursor': None,
            'total': 0,
            'total_capped': False,
            'total_unknown': False,
            'level': 'country',
            'places': [],
        },
    )
    _go(stub, page, app_url, PLACES)
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('No places yet', timeout=ACTION_TIMEOUT_MS)
    expect(empty.get_by_role('link', name='Back to the library')).to_be_visible()


def test_a_failed_places_read_shows_the_served_sentence(stub, page, app_url):
    serve_places(stub)
    hold(stub, r'/library/places$', fail=True)
    _go(stub, page, app_url, PLACES)
    expect(page.get_by_test_id('error-state')).to_contain_text(
        SERVER_FAILURE['detail'], timeout=ACTION_TIMEOUT_MS
    )


def test_a_slow_places_read_shows_placeholders(stub, page, app_url):
    serve_places(stub)
    hold(stub, r'/library/places$', fail=False)
    _go(stub, page, app_url, PLACES)
    expect(page.get_by_test_id('places-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


# ------------------------------------------------------------------- map


def _open_map(stub, page, app_url, viewport=DESKTOP, **serve):
    seen = serve_map(stub, **serve)
    _go(stub, page, app_url, f'{PLACES}?view=map', viewport)
    return seen


def test_the_map_draws_the_served_cells_and_a_cell_opens_its_area(stub, page, app_url):
    serve_search(stub)
    with page.expect_request(lambda r: '/map/cells' in r.url) as asked:
        _open_map(stub, page, app_url)
    expect(page.get_by_test_id('places-map-counts')).to_have_text(
        '1,920 photos with a location, 88 without; 1 GPS track', timeout=ACTION_TIMEOUT_MS
    )
    page.locator(CANVAS).wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)
    assert 'bbox=' in asked.value.url and 'zoom=' in asked.value.url
    box = page.locator(CANVAS).bounding_box()
    page.mouse.click(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    expect(page).to_have_url(
        re.compile(r'search\?bbox=-9\.2%2C38\.6%2C-9%2C38\.8$'), timeout=ACTION_TIMEOUT_MS
    )


def test_the_map_reads_the_routes_of_the_area_it_shows(stub, page, app_url):
    serve_search(stub)
    with page.expect_request(lambda r: '/map/routes' in r.url) as asked:
        _open_map(stub, page, app_url)
    page.locator(CANVAS).wait_for(timeout=ACTION_TIMEOUT_MS)
    assert 'bbox=' in asked.value.url


def test_a_library_with_no_located_photo_and_no_track_says_so_instead_of_an_empty_map(
    stub, page, app_url
):
    _open_map(stub, page, app_url, located=0, available=False)
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'No map yet', timeout=ACTION_TIMEOUT_MS
    )


def test_a_library_that_keeps_no_locations_says_so(stub, page, app_url):
    _open_map(stub, page, app_url, available=False, policy='drop')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'does not keep', timeout=ACTION_TIMEOUT_MS
    )


def test_a_failed_map_read_shows_the_served_sentence(stub, page, app_url):
    serve_map(stub)
    hold(stub, r'/map$', fail=True)
    _go(stub, page, app_url, f'{PLACES}?view=map')
    expect(page.get_by_test_id('error-state')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


# ---------------------------------------------------------------- tracks


def test_the_tracks_view_lists_every_track_and_a_card_opens_it(stub, page, app_url):
    serve_tracks(stub)
    serve_map(stub)
    _go(stub, page, app_url, f'{PLACES}?view=tracks')
    cards = page.get_by_test_id('track-card')
    expect(cards).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    expect(cards.nth(1)).to_contain_text('2,400 points')
    expect(cards.first).to_contain_text('Garmin')
    expect(cards.first).to_contain_text('GPS track')
    # The title is the served words, never the file name; the file name is its own line.
    expect(cards.first.locator('span[title]').first).to_have_text('GPS track of June 14, 2019')
    expect(cards.first.locator('span[title="lisbon.gpx"]')).to_have_text('lisbon.gpx')
    expect(cards.nth(2)).to_contain_text('Track from a video')
    expect(page.get_by_text('3 tracks')).to_be_visible()
    cards.first.click()
    expect(page).to_have_url(re.compile(rf'{TRACK}$'))


def test_the_view_switch_moves_between_places_map_and_tracks(stub, page, app_url):
    serve_tracks(stub)
    serve_map(stub)
    _places(stub, page, app_url)
    switch = page.get_by_role('radiogroup', name='Show')
    switch.get_by_role('radio', name='Tracks').click()
    expect(page).to_have_url(re.compile(r'view=tracks$'))
    expect(page.get_by_test_id('track-card').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    switch.get_by_role('radio', name='Places').click()
    expect(page).to_have_url(re.compile(r'places$'))
    expect(_cards(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_no_tracks_says_what_appears_here(stub, page, app_url):
    stub.on(
        'GET',
        r'/library/tracks$',
        {
            'next_cursor': None,
            'total': 0,
            'total_capped': False,
            'total_unknown': False,
            'tracks': [],
        },
    )
    _go(stub, page, app_url, f'{PLACES}?view=tracks')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'No tracks yet', timeout=ACTION_TIMEOUT_MS
    )


# ----------------------------------------------------------- one track


def test_the_marker_follows_the_slider_on_the_served_points(stub, page, app_url):
    cursors = _track(stub, page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text(
        'GPS track of June 14, 2019', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_text('GPX file')).to_be_visible()
    expect(page.get_by_text('Garmin')).to_be_visible()
    expect(_marker(page)).to_have_attribute(
        'data-t', '2019-06-14T08:00:00Z', timeout=ACTION_TIMEOUT_MS
    )
    slider = page.get_by_label('Time on the track')
    slider.fill('500')
    expect(_marker(page)).to_have_attribute('data-t', '2019-06-14T08:48:00Z')
    expect(_marker(page)).to_have_attribute('data-lat', '38.72')
    expect(_marker(page)).to_have_attribute('data-lon', '-9.12')
    expect(page.get_by_test_id('track-position')).to_contain_text('3.4 m/s')
    # The second page of points is read behind the first, so the slider reaches the end.
    expect(page.get_by_test_id('track-more-points')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert cursors == [None, '3']
    slider.fill('1000')
    expect(_marker(page)).to_have_attribute('data-t', '2019-06-14T10:00:00Z')
    expect(_marker(page)).to_have_attribute('data-lat', '38.75')


def test_the_slider_moves_with_the_arrow_keys_too(stub, page, app_url):
    _track(stub, page, app_url)
    slider = page.get_by_label('Time on the track')
    expect(_marker(page)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    slider.focus()
    slider.press('End')
    expect(_marker(page)).to_have_attribute('data-t', '2019-06-14T10:00:00Z')
    slider.press('Home')
    expect(_marker(page)).to_have_attribute('data-t', '2019-06-14T08:00:00Z')


def _viewer_reads_fail(stub):
    """The viewer's reads for a photo of the track answer with a failure: these tests only follow
    the link, and the stub library has no such photo."""
    stub.on('GET', r'/library/photos/along-\d+(?:/neighbours)?$', (404, SERVER_FAILURE))


def test_a_photo_pin_opens_the_photo_in_the_viewer(stub, page, app_url):
    _track(stub, page, app_url)
    pins = page.get_by_test_id('track-pin')
    expect(pins).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    expect(pins.first).to_have_attribute('aria-label', re.compile(r'Open the photo taken at'))
    _viewer_reads_fail(stub)
    pins.first.click()
    expect(page).to_have_url(re.compile(rf'{LIBRARY_URL}/photo/along-1{IN_TRACK}'))


def test_the_photos_along_the_track_are_also_listed_as_links(stub, page, app_url):
    _track(stub, page, app_url)
    links = page.get_by_test_id('photo-along')
    expect(links).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    # Each entry shows its picture, so a person can tell the photos apart without opening one.
    expect(links.first.locator('img')).to_have_attribute(
        'src', re.compile(r'/library/photos/along-1/thumbnail')
    )
    _viewer_reads_fail(stub)
    links.nth(2).click()
    expect(page).to_have_url(re.compile(rf'/photo/along-4{IN_TRACK}'))


def test_a_track_with_no_photos_or_points_is_an_empty_state_with_a_way_back(stub, page, app_url):
    _track(stub, page, app_url, photos=False, points=False)
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('This track has nothing to show', timeout=ACTION_TIMEOUT_MS)
    expect(empty).to_contain_text('no recorded positions')
    expect(page.get_by_test_id('track-screen')).to_have_count(0)
    serve_places(stub)
    back = empty.get_by_test_id('track-empty-back')
    expect(back).to_have_text('Show all tracks')
    back.click()
    expect(page).to_have_url(re.compile(r'places\?view=tracks$'))


def test_a_failed_track_read_shows_the_served_sentence(stub, page, app_url):
    serve_tracks(stub)
    hold(stub, r'/library/tracks/[^/]+$', fail=True)
    _go(stub, page, app_url, TRACK)
    expect(page.get_by_test_id('error-state')).to_contain_text(
        SERVER_FAILURE['detail'], timeout=ACTION_TIMEOUT_MS
    )


def test_a_slow_track_read_shows_the_layout_as_placeholders(stub, page, app_url):
    serve_tracks(stub)
    hold(stub, r'/library/tracks/[^/]+$', fail=False)
    _go(stub, page, app_url, TRACK)
    expect(page.get_by_test_id('track-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('path', ['', '?view=map', '?view=tracks'])
def test_nothing_scrolls_sideways_at_430(stub, page, app_url, path):
    serve_places(stub)
    serve_tracks(stub)
    serve_map(stub)
    _go(stub, page, app_url, f'{PLACES}{path}', NARROW)
    expect(page.get_by_role('heading', level=1)).to_have_text('Places')
    page.wait_for_load_state('networkidle')
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


def test_the_track_page_fits_430_with_a_usable_slider(stub, page, app_url):
    _track(stub, page, app_url, NARROW)
    slider = page.get_by_label('Time on the track')
    expect(slider).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert slider.bounding_box()['height'] >= 44
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


# ------------------------------------------------------------------ axe


def _places_full(stub, page, app_url, viewport):
    _places(stub, page, app_url, '?in=country%3APT~Portugal', viewport)


def _places_empty(stub, page, app_url, viewport):
    stub.on(
        'GET',
        r'/library/places$',
        {
            'next_cursor': None,
            'total': 0,
            'total_capped': False,
            'total_unknown': False,
            'level': 'country',
            'places': [],
        },
    )
    _go(stub, page, app_url, PLACES, viewport)
    expect(page.get_by_test_id('empty-state')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _map_view(stub, page, app_url, viewport):
    serve_map(stub)
    _go(stub, page, app_url, f'{PLACES}?view=map', viewport)
    page.locator(CANVAS).wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)


def _tracks_view(stub, page, app_url, viewport):
    serve_tracks(stub)
    _go(stub, page, app_url, f'{PLACES}?view=tracks', viewport)
    expect(page.get_by_test_id('track-card').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _track_view(stub, page, app_url, viewport):
    _track(stub, page, app_url, viewport)
    expect(page.get_by_test_id('track-pin').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)


@pytest.mark.parametrize('width', [DESKTOP, NARROW], ids=['1440', '430'])
@pytest.mark.parametrize(
    'setup', [_places_full, _places_empty, _map_view, _tracks_view, _track_view]
)
def test_places_and_tracks_have_no_axe_violations(stub, page, app_url, width, setup):
    setup(stub, page, app_url, width)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)


def test_the_trail_links_are_at_least_24_px_high(stub, page, app_url):
    _places(stub, page, app_url, '?in=country%3APT~Portugal&in=admin1%3APT.14~Lisbon')
    links = page.get_by_test_id('places-trail').get_by_role('link')
    expect(links.first).to_be_visible()
    for i in range(links.count()):
        box = links.nth(i).bounding_box()
        assert box['height'] >= 24 and box['width'] >= 24, (i, box)


FOCUS_WINDOW_MS = 4000  # the viewer waits this long for the opener to be drawn again (viewerFocus WAIT_MS); a map re-draws its pins late on a loaded host


def _focus_is_on(page, testid, image_id):
    return page.wait_for_function(
        """([t, id]) => {
          const a = document.activeElement;
          return !!a && a.dataset.testid === t && a.dataset.imageId === id;
        }""",
        arg=[testid, image_id],
        timeout=FOCUS_WINDOW_MS,
    )


def test_escape_in_the_viewer_returns_focus_to_the_pin_it_opened_from(stub, page, app_url):
    _track(stub, page, app_url)
    pins = page.get_by_test_id('track-pin')
    expect(pins).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    image_id = pins.first.get_attribute('data-image-id')
    _viewer_reads_fail(stub)
    pins.first.click()
    expect(page).to_have_url(re.compile(rf'{LIBRARY_URL}/photo/{image_id}{IN_TRACK}'))
    page.keyboard.press('Escape')
    expect(page).to_have_url(re.compile(r'/tracks/'))
    _focus_is_on(page, 'track-pin', image_id)


def test_escape_in_the_viewer_returns_focus_to_the_link_it_opened_from(stub, page, app_url):
    _track(stub, page, app_url)
    links = page.get_by_test_id('photo-along')
    expect(links).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    image_id = links.first.get_attribute('data-image-id')
    _viewer_reads_fail(stub)
    links.first.focus()
    links.first.press('Enter')
    expect(page).to_have_url(re.compile(rf'{LIBRARY_URL}/photo/{image_id}{IN_TRACK}'))
    page.keyboard.press('Escape')
    expect(page).to_have_url(re.compile(r'/tracks/'))
    _focus_is_on(page, 'photo-along', image_id)
