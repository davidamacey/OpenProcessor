"""Pinned people and what waits for review: a pinned person is first in People and says so, the
selection bar and the person's menu pin and unpin with Undo, the server's limit is shown as it is
served, and the banner states the served counts of what waits. The people sections of the library
settings (faces on or off, face names in files) are here too."""

from __future__ import annotations

import re

from calendar_stub import serve_calendar
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_ranking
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


# --- the people sections of the library settings ---------------------------------------------


def _open_settings(stub, page, app_url, viewport=DESKTOP):
    data = serve_calendar(stub)
    serve_ranking(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/settings')
    expect(page.get_by_test_id('setting-faces-enabled')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return data


def _setting_patches(stub):
    return [b for m, p, b in stub.calls if m == 'PATCH' and p.endswith('/library/settings')]


def test_the_settings_have_a_faces_section_and_a_face_names_section(stub, page, app_url):
    data = _open_settings(stub, page, app_url)
    expect(page.get_by_role('heading', name='Faces', exact=True)).to_be_visible()
    expect(page.get_by_role('heading', name='Face names in files')).to_be_visible()
    assert data.settings['faces_enabled'] is True
    expect(page.get_by_test_id('setting-faces-enabled')).to_be_checked()
    expect(page.get_by_test_id('setting-face-regions-import')).not_to_be_checked()
    stub.assert_fail_closed()


def test_turning_faces_off_applies_at_once_and_undo_turns_them_on(stub, page, app_url):
    data = _open_settings(stub, page, app_url)
    page.get_by_test_id('setting-faces-enabled').uncheck()
    expect(page.get_by_text('Face recognition is off')).to_be_visible()
    assert data.settings['faces_enabled'] is False
    assert _setting_patches(stub)[0]['faces_enabled'] is False
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Setting restored')).to_be_visible()
    assert data.settings['faces_enabled'] is True
    stub.assert_fail_closed()


def test_the_face_name_switches_write_their_own_setting(stub, page, app_url):
    data = _open_settings(stub, page, app_url)
    page.get_by_test_id('setting-face-regions-import').check()
    expect(page.get_by_text('Reading face names from files is on')).to_be_visible()
    page.get_by_test_id('setting-face-regions-export').check()
    expect(page.get_by_text('Writing face names into files is on')).to_be_visible()
    assert data.settings['face_regions_import'] and data.settings['face_regions_export']
    stub.assert_fail_closed()


def test_a_refused_write_shows_the_served_sentence_and_the_switch_goes_back(stub, page, app_url):
    _open_settings(stub, page, app_url)
    stub.on('PATCH', r'/library/settings$', (409, {'detail': 'Face names cannot be read yet.'}))
    page.get_by_test_id('setting-face-regions-import').check()
    expect(page.get_by_test_id('people-settings-error')).to_have_text(
        'Face names cannot be read yet.'
    )
    expect(page.get_by_test_id('setting-face-regions-import')).not_to_be_checked()
    stub.assert_fail_closed()


def test_a_failed_read_of_the_people_settings_has_a_retry(stub, page, app_url):
    data = serve_calendar(stub)
    serve_ranking(stub)
    reads = []
    failing = [True]

    def read(_request, _match):
        reads.append(1)
        # the page's own read answers; the people sections' read fails until the test lets it
        if len(reads) > 1 and failing[0]:
            return (500, {'detail': 'The settings could not be read.'})
        return data.settings

    stub.on('GET', r'/library/settings$', read)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/settings')
    expect(page.get_by_test_id('people-settings-failed')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    failing[0] = False
    page.get_by_test_id('people-settings-retry').click()
    expect(page.get_by_test_id('setting-faces-enabled')).to_be_visible()
    stub.assert_fail_closed()


def test_the_people_settings_fit_a_phone(stub, page, app_url):
    _open_settings(stub, page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    for test_id in ('setting-faces-enabled', 'setting-face-regions-import'):
        label = page.get_by_test_id(test_id).locator('xpath=ancestor::label')
        assert label.bounding_box()['height'] >= 44
    stub.assert_fail_closed()
