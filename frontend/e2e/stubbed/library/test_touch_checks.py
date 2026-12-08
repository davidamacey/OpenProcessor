"""On a touch screen there is no hover. The select check of a photo or a person stays hidden until
something is selected (a long press on a photo, or the People screen's Select button, starts a
selection), while the open-photo icon of a face, which has no other way in, shows without hover.
The context here has touch, so `(hover: none)` matches."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import serve_search


@pytest.fixture
def browser_context_args(browser_context_args):
    return {**browser_context_args, 'has_touch': True, 'is_mobile': True}


def _opacity(locator):
    return float(locator.evaluate('(el) => getComputedStyle(el).opacity'))


def test_the_photo_check_is_hidden_until_a_long_press_starts_a_selection(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    page.set_viewport_size({'width': 430, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    checks = page.get_by_test_id('photo-check')
    expect(checks.first).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('matchMedia("(hover: none)").matches')
    assert _opacity(checks.first) == 0
    assert _opacity(checks.nth(1)) == 0
    tile = page.get_by_test_id('photo-tile').first
    tile.evaluate(
        """(el) => el.dispatchEvent(new PointerEvent('pointerdown',
            {bubbles: true, pointerType: 'touch', clientX: 10, clientY: 10}))"""
    )
    page.wait_for_timeout(700)
    tile.evaluate(
        "(el) => el.dispatchEvent(new PointerEvent('pointerup', {bubbles: true, pointerType: 'touch'}))"
    )
    page.wait_for_function(
        """() => [...document.querySelectorAll('[data-testid=photo-check]')]
            .every((c) => getComputedStyle(c).opacity === '1')""",
        timeout=ACTION_TIMEOUT_MS,
    )
    expect(tile).to_have_attribute('data-selected', 'true')


def test_the_face_open_icon_shows_on_a_touch_screen_and_the_person_check_does_not(
    stub, page, app_url
):
    data = serve_people(stub)
    page.set_viewport_size({'width': 1024, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/people')
    check = page.get_by_test_id('person-check').first
    expect(check).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    assert _opacity(check) == 0
    page.goto(f'{app_url}{LIBRARY_URL}/people/{data.person("Ana").id}?tab=faces')
    link = page.get_by_test_id('face-tile').first.get_by_role('link')
    expect(link).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        """() => getComputedStyle(document.querySelector(
            '[data-testid=face-tile] a')).opacity === '1'""",
        timeout=ACTION_TIMEOUT_MS,
    )
