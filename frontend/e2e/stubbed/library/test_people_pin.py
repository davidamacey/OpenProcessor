"""Pinned people and what waits for review: a pinned person is first in People and says so, the
selection bar and the person's menu pin and unpin with Undo, the server's limit is shown as it is
served, and the banner states the served counts of what waits."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from viewer9_stub import SENTENCE_PIN_LIMIT, serve_viewer9


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PEOPLE_URL = f'{LIBRARY_URL}/people'


def _open(page, app_url, path=PEOPLE_URL, viewport=DESKTOP, ready='person-tile'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    page.get_by_test_id(ready).first.wait_for(timeout=ACTION_TIMEOUT_MS)


def _names(page):
    return page.get_by_test_id('person-tile').locator('a span.truncate').all_inner_texts()


def _choose(page, *names):
    page.get_by_test_id('people-select').click()
    for name in names:
        page.get_by_role('button', name=f'Select {name}').first.click()


def _patches(stub):
    return [b for m, p, b in stub.calls if m == 'PATCH' and re.search(r'/people/person-\d+$', p)]


def test_a_pinned_person_is_first_and_says_so(stub, page, app_url):
    v = serve_viewer9(stub)
    v.pinned.append(v.people.person('Hugo').id)
    _open(page, app_url)
    assert _names(page)[0] == 'Hugo'
    first = page.get_by_test_id('person-tile').first
    expect(first.get_by_test_id('person-pinned')).to_have_text('Pinned')
    expect(first.get_by_role('link')).to_have_attribute('aria-label', re.compile(r', pinned$'))
    expect(page.get_by_test_id('person-pinned')).to_have_count(1)
    stub.assert_fail_closed()


def test_pinning_selected_people_applies_at_once_and_undo_unpins(stub, page, app_url):
    v = serve_viewer9(stub)
    _open(page, app_url)
    _choose(page, 'Hugo')
    pin = page.get_by_test_id('people-bulk-pin')
    expect(pin).to_have_attribute('aria-label', 'Pin')
    pin.click()
    expect(page.get_by_text('1 person pinned to the top')).to_be_visible()
    assert v.pinned == [v.people.person('Hugo').id]
    assert _patches(stub)[0]['pinned'] is True
    assert _names(page)[0] == 'Hugo'
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('1 person unpinned')).to_be_visible()
    assert v.pinned == []
    expect(page.get_by_test_id('person-pinned')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_selection_bar_offers_unpin_for_pinned_people(stub, page, app_url):
    v = serve_viewer9(stub)
    v.pinned.append(v.people.person('Hugo').id)
    _open(page, app_url)
    _choose(page, 'Hugo')
    expect(page.get_by_test_id('people-bulk-pin')).to_have_attribute('aria-label', 'Unpin')
    stub.assert_fail_closed()


def test_the_served_limit_of_pinned_people_is_shown_as_served(stub, page, app_url):
    v = serve_viewer9(stub)
    v.max_pinned = 0
    _open(page, app_url)
    _choose(page, 'Hugo')
    page.get_by_test_id('people-bulk-pin').click()
    expect(page.get_by_text(SENTENCE_PIN_LIMIT)).to_be_visible()
    assert v.pinned == []
    stub.assert_fail_closed()


def test_a_person_page_pins_from_its_menu_and_undoes(stub, page, app_url):
    v = serve_viewer9(stub)
    hugo = v.people.person('Hugo')
    _open(page, app_url, f'{PEOPLE_URL}/{hugo.id}', ready='person-menu')
    page.get_by_test_id('person-menu').click()
    page.get_by_test_id('person-menu-pin').click()
    expect(page.get_by_text('Pinned to the top of People')).to_be_visible()
    expect(page.get_by_text('Pinned', exact=True).first).to_be_visible()
    assert v.pinned == [hugo.id]
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Unpinned', exact=True)).to_be_visible()
    assert v.pinned == []
    page.get_by_test_id('person-menu').click()
    expect(page.get_by_test_id('person-menu-pin')).to_have_text('Pin to the top')
    stub.assert_fail_closed()


def test_the_banner_states_the_served_counts_and_shows_the_unnamed_people(stub, page, app_url):
    serve_viewer9(stub)
    _open(page, app_url)
    banner = page.get_by_test_id('review-banner')
    expect(banner).to_contain_text('25 faces to review')
    expect(banner).to_contain_text('18 people to name')
    page.get_by_test_id('review-show-unnamed').click()
    expect(page.get_by_role('radio', name='Unnamed')).to_be_checked()
    assert set(_names(page)) == {'Unnamed person'}
    stub.assert_fail_closed()


def test_a_capped_count_has_a_plus_and_nothing_waiting_shows_no_banner(stub, page, app_url):
    v = serve_viewer9(stub)
    v.review.update(review_faces=10000, review_faces_capped=True)
    _open(page, app_url)
    expect(page.get_by_test_id('review-faces')).to_have_text('10,000+ faces to review')
    v.review.update(review_faces=0, review_faces_capped=False, unnamed_people=0)
    page.reload()
    page.get_by_test_id('person-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('grouping-status')).to_be_visible()
    expect(page.get_by_test_id('review-banner')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_banner_fits_a_phone(stub, page, app_url):
    serve_viewer9(stub)
    _open(page, app_url, viewport=NARROW)
    expect(page.get_by_test_id('review-banner')).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    button = page.get_by_test_id('review-show-unnamed').bounding_box()
    assert button['height'] >= 44
    stub.assert_fail_closed()
