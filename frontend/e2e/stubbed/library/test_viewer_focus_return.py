"""Closing the photo viewer returns focus to what opened it (UX rule 7.2): a search result, a
photo pin on a track and a photo in the list along the track, as the timeline's tile already
does. The photo itself need not be served: the viewer shows its failure and still closes."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import SERVER_FAILURE, TRACK_ID, serve_map, serve_search, serve_tracks


SEARCH = f'{LIBRARY_URL}/search?q=beach'
TRACK = f'{LIBRARY_URL}/tracks/{TRACK_ID}'
DESKTOP = {'width': 1440, 'height': 900}


def _unserved_photo(stub):
    stub.on('GET', r'/library/photos/[^/]+(?:/neighbours)?$', (404, SERVER_FAILURE))


def _close_with_escape(page):
    page.get_by_test_id('viewer-close').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')


def _focused_opener(page):
    return page.evaluate(
        """() => {
          const el = document.activeElement;
          return el && el !== document.body
            ? { testid: el.dataset.testid ?? null, id: el.dataset.imageId ?? null }
            : null;
        }"""
    )


def test_a_search_result_gets_focus_back_when_the_viewer_closes(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    _unserved_photo(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SEARCH}')
    tile = page.get_by_test_id('photo-tile').nth(1)
    expect(tile).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    image_id = tile.get_attribute('data-image-id')
    tile.click()
    expect(page).to_have_url(re.compile(r'/photo/'))
    _close_with_escape(page)
    expect(page).to_have_url(re.compile(r'/search\?q=beach'))
    expect(page.locator(f'[data-image-id="{image_id}"]').first).to_be_focused(
        timeout=ACTION_TIMEOUT_MS
    )


def test_a_track_pin_gets_focus_back_when_the_viewer_closes(stub, page, app_url):
    serve_library(stub)
    serve_tracks(stub)
    serve_map(stub)
    _unserved_photo(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{TRACK}')
    pins = page.get_by_test_id('track-pin')
    expect(pins).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    image_id = pins.nth(1).get_attribute('data-image-id')
    pins.nth(1).click()
    expect(page).to_have_url(re.compile(r'/photo/'))
    _close_with_escape(page)
    expect(page).to_have_url(re.compile(r'/tracks/'))
    expect(page.locator(f'[data-testid="track-pin"][data-image-id="{image_id}"]')).to_be_focused(
        timeout=ACTION_TIMEOUT_MS
    )


def test_a_photo_along_the_track_gets_focus_back_when_the_viewer_closes(stub, page, app_url):
    serve_library(stub)
    serve_tracks(stub)
    serve_map(stub)
    _unserved_photo(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{TRACK}')
    links = page.get_by_test_id('photo-along')
    expect(links).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    image_id = links.nth(1).get_attribute('data-image-id')
    assert image_id, 'the link names the photo it opens'
    links.nth(1).click()
    expect(page).to_have_url(re.compile(r'/photo/'))
    _close_with_escape(page)
    expect(page).to_have_url(re.compile(r'/tracks/'))
    expect(page.locator(f'[data-testid="photo-along"][data-image-id="{image_id}"]')).to_be_focused(
        timeout=ACTION_TIMEOUT_MS
    )
