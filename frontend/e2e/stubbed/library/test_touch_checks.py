"""On a touch screen there is no hover, so the select check of a photo and the open-photo icon of
a face show without it (UX rule 7.4): the context here has touch, so `(hover: none)` matches."""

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


def test_the_photo_check_shows_on_a_touch_screen_without_hover(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    page.set_viewport_size({'width': 430, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    check = page.get_by_test_id('photo-check').first
    expect(check).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        "() => getComputedStyle(document.querySelector('[data-testid=photo-check]')).opacity === '1'",
        timeout=ACTION_TIMEOUT_MS,
    )
    assert page.evaluate('matchMedia("(hover: none)").matches')


def test_the_face_open_icon_and_person_check_show_on_a_touch_screen(stub, page, app_url):
    data = serve_people(stub)
    page.set_viewport_size({'width': 1024, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/people')
    check = page.get_by_test_id('person-check').first
    expect(check).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        "() => getComputedStyle(document.querySelector('[data-testid=person-check]')).opacity === '1'",
        timeout=ACTION_TIMEOUT_MS,
    )
    page.goto(f'{app_url}{LIBRARY_URL}/people/{data.person("Ana").id}?tab=faces')
    link = page.get_by_test_id('face-tile').first.get_by_role('link')
    expect(link).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        """() => getComputedStyle(document.querySelector(
            '[data-testid=face-tile] a')).opacity === '1'""",
        timeout=ACTION_TIMEOUT_MS,
    )
