"""One page edge: every library screen's header starts at the same x and y (UX rule 1, 6.3), the
gutter of `PageShell`, at desktop and at 430 px. The reference is the People screen, which
already sits in the shell."""

from __future__ import annotations

import time

from calendar_stub import serve_calendar
from collections_stub import PORTUGAL_ID, serve_collections, serve_duplicates
from exclusions_stub import serve_exclusions
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library, serve_report
from stub_places_search import serve_map, serve_places, serve_search


LIB = LIBRARY_URL
# The header block holds the title row, which centres the title beside taller buttons, and the one
# back link of a page below a list; the block's own corner is where the shell puts the page.
TITLE_BOX = """() => {
  const h1 = document.querySelector('h1');
  const r = (h1.closest('header') ?? h1).getBoundingClientRect();
  return { x: Math.round(r.left * 10) / 10, y: Math.round(r.top * 10) / 10 };
}"""


def _collections(stub):
    serve_collections(stub)


def _people_data(stub):
    return serve_people(stub)


def _search(stub):
    serve_library(stub)
    serve_search(stub)


def _places(stub):
    serve_library(stub)
    serve_places(stub)
    serve_search(stub)
    serve_map(stub)


def _report(stub):
    serve_library(stub)
    serve_report(stub)


def _exclusions(stub):
    serve_exclusions(stub)


def _settings(stub):
    serve_calendar(stub)


# (name, path, setup, element that says the screen is ready)
ROUTES = [
    ('people', f'{LIB}/people', _people_data, 'person-tile'),
    ('timeline', LIB, _collections, 'photo-tile'),
    ('recent', f'{LIB}/recent', _collections, 'photo-tile'),
    ('hidden', f'{LIB}/hidden', _collections, 'photo-tile'),
    ('archived', f'{LIB}/archived', _collections, 'photo-tile'),
    ('album', f'{LIB}/albums/{PORTUGAL_ID}', _collections, 'photo-tile'),
    ('favourites', f'{LIB}/albums/favourites', _collections, 'photo-tile'),
    ('albums', f'{LIB}/albums', _collections, 'collections-grid'),
    ('keywords', f'{LIB}/keywords', _collections, 'keywords-page'),
    ('trash', f'{LIB}/trash', _collections, 'trash-grid'),
    ('smart-albums', f'{LIB}/smart-albums', _collections, 'collections-grid'),
    ('smart-album-new', f'{LIB}/smart-albums/new', _collections, 'smart-album-editor'),
    ('duplicates', f'{LIB}/duplicates', serve_duplicates, 'duplicates-page'),
    ('search', f'{LIB}/search?q=beach', _search, 'search-screen'),
    ('places', f'{LIB}/places', _places, 'places-grid'),
    ('metadata', f'{LIB}/metadata', _report, 'report-stats'),
]
# Screens in the default (7xl) page width and screens in the wide one, the two widths a pane holds.
NARROW_PAGES = [
    ('exclusions', f'{LIB}/exclusions', _exclusions, 'rule-row'),
    ('settings', f'{LIB}/settings', _settings, 'setting-memories-enabled'),
]


def _title_boxes(stub, page, app_url, viewport, routes=ROUTES):
    page.set_viewport_size(viewport)
    found = {}
    for name, path, setup, ready in routes:
        setup(stub)
        page.goto(f'{app_url}{path}')
        expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
        page.wait_for_load_state('networkidle')
        found[name] = page.evaluate(TITLE_BOX)
    return found


def _assert_one_edge(found):
    reference = found['people']
    off = {name: box for name, box in found.items() if box != reference}
    assert off == {}, f'titles not at the People title {reference}: {off}'


def test_every_library_title_starts_at_the_same_place_at_1440(stub, page, app_url):
    _assert_one_edge(_title_boxes(stub, page, app_url, {'width': 1440, 'height': 900}))


def test_every_library_title_starts_at_the_same_place_at_430(stub, page, app_url):
    found = _title_boxes(stub, page, app_url, {'width': 430, 'height': 900})
    assert found['people']['x'] == 16
    _assert_one_edge(found)


def test_the_people_title_stays_in_view_when_the_tile_size_arrives_after_the_list(
    stub, page, app_url
):
    # The person's tile size is read once per visit; on a slow link it comes after the first tiles,
    # and the new pack must not scroll the screen to the list's first row, hiding the title above it.
    def late(route):
        time.sleep(1.5)
        route.fallback()

    page.route('**/account/ui_preferences', late)
    page.set_viewport_size({'width': 430, 'height': 900})
    _people_data(stub)
    page.goto(f'{app_url}{LIB}/people')
    expect(page.get_by_test_id('person-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_load_state('networkidle')
    page.wait_for_timeout(500)
    assert page.evaluate(TITLE_BOX)['y'] > 0


def test_the_photo_grid_lines_up_with_the_title_at_2560(stub, page, app_url):
    # The title sits in the capped page shell; a grid that ignored the cap started left of it.
    page.set_viewport_size({'width': 2560, 'height': 1000})
    for path in (LIB, f'{LIB}/recent', f'{LIB}/albums/{PORTUGAL_ID}'):
        _collections(stub)
        page.goto(f'{app_url}{path}')
        expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
        title_x = page.evaluate(TITLE_BOX)['x']
        tile_x = page.get_by_test_id('photo-tile-box').first.bounding_box()['x']
        assert abs(tile_x - title_x) <= 1, (path, title_x, tile_x)


def test_a_narrow_and_a_wide_screen_start_at_the_same_left_edge_at_2560(stub, page, app_url):
    # Centring each width in a 2,336 px pane made the title jump between neighbouring screens.
    viewport = {'width': 2560, 'height': 1000}
    found = _title_boxes(stub, page, app_url, viewport, [*ROUTES, *NARROW_PAGES])
    assert found['exclusions']['x'] == found['people']['x'], found
    assert found['settings']['x'] == found['people']['x'], found
    _assert_one_edge(found)
