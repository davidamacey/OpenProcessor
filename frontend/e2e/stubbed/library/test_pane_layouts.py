"""Library screens switch layout on the width of their pane, not of the window (UX rules 6.3, 7.4).

The library sits beside a 224 px sidebar, so a 768 px window leaves a pane of about 544 px. These
screens used to switch on the window's `md:` and kept a desktop layout in a tablet-sized pane: the
track map was a 160 px column, the search results shared 256 px with the facets and the stack
tiles were 86 px squares. They read the pane's width instead (Tailwind v4 container queries,
tailwindcss.com/docs/responsive-design#container-queries)."""

from __future__ import annotations

from collections_stub import serve_duplicates
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stacks_stub import serve_stacks
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import TRACK_ID, serve_map, serve_search, serve_tracks


TABLET = {'width': 768, 'height': 1000}
DESKTOP = {'width': 1440, 'height': 900}
# The least a tile or the results column may be before it stops being usable.
MIN_TILE = 130
MIN_MAP = 380


def _open(page, app_url, path, ready, viewport):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _width(locator) -> float:
    return locator.first.bounding_box()['width']


def test_the_track_map_is_not_a_sliver_beside_the_side_panel_at_768(stub, page, app_url):
    serve_tracks(stub)
    serve_map(stub)
    serve_library(stub)
    _open(page, app_url, f'{LIBRARY_URL}/tracks/{TRACK_ID}', 'track-screen', TABLET)
    expect(page.get_by_test_id('track-position')).to_be_visible()
    screen = page.get_by_test_id('track-screen').bounding_box()
    side = page.get_by_test_id('track-position').bounding_box()
    # In a 544 px pane the side panel goes under the map, so both use the pane's width.
    assert side['y'] >= screen['y'] + 200, (screen, side)
    assert _width(page.get_by_test_id('track-screen').locator('> div').first) >= MIN_MAP


def test_the_track_map_sits_beside_the_side_panel_at_1440(stub, page, app_url):
    serve_tracks(stub)
    serve_map(stub)
    serve_library(stub)
    _open(page, app_url, f'{LIBRARY_URL}/tracks/{TRACK_ID}', 'track-screen', DESKTOP)
    expect(page.get_by_test_id('track-position')).to_be_visible()
    screen = page.get_by_test_id('track-screen').bounding_box()
    side = page.get_by_test_id('track-position').bounding_box()
    assert side['y'] < screen['y'] + 200, (screen, side)
    assert side['x'] > screen['x'] + screen['width'] / 2


def test_the_stack_tiles_are_not_86_pixel_squares_at_768(stub, page, app_url):
    serve_stacks(stub)
    _open(page, app_url, f'{LIBRARY_URL}/stacks', 'stack-card', TABLET)
    assert _width(page.get_by_test_id('stack-card')) >= MIN_TILE


def test_the_duplicate_tiles_are_not_86_pixel_squares_at_768(stub, page, app_url):
    serve_duplicates(stub)
    _open(page, app_url, f'{LIBRARY_URL}/duplicates', 'duplicate-group', TABLET)
    assert _width(page.get_by_test_id('duplicate-group')) >= MIN_TILE


def test_search_keeps_its_facets_in_the_drawer_while_the_pane_is_narrow(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    _open(page, app_url, f'{LIBRARY_URL}/search?q=beach', 'search-screen', TABLET)
    expect(page.get_by_test_id('open-facets')).to_be_visible()
    expect(page.get_by_role('complementary', name='Facets')).to_be_hidden()
    # The results take the pane, not what the facet column leaves.
    assert _width(page.get_by_test_id('search-results')) >= 480


def test_search_shows_its_facet_column_when_the_pane_is_wide(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    _open(page, app_url, f'{LIBRARY_URL}/search?q=beach', 'search-screen', DESKTOP)
    expect(page.get_by_role('complementary', name='Facets')).to_be_visible()
    expect(page.get_by_test_id('open-facets')).to_be_hidden()
