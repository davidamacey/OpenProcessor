"""Face recognition off: the people screens show the server's sentence and the next steps (turn it
on in the settings when the library can, remove the faces found so far), the removal counts first
and asks once, and the review banner links to the person the server names."""

from __future__ import annotations

import re

from calendar_stub import serve_calendar
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_ranking
from viewer9_stub import SENTENCE_FACES_OFF_LIBRARY, SENTENCE_FACES_OFF_SERVER, serve_viewer9


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PEOPLE_URL = f'{LIBRARY_URL}/people'


def _open_off(stub, page, app_url, viewport=DESKTOP, *, server=False):
    v = serve_viewer9(stub)
    v.turn_faces_off(server=server)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{PEOPLE_URL}')
    page.get_by_test_id('faces-off').wait_for(timeout=ACTION_TIMEOUT_MS)
    return v


def _purge_calls(stub):
    return [b for m, p, b in stub.calls if m == 'POST' and p.endswith('/people/purge')]


def test_the_people_screen_says_why_and_offers_the_settings_and_the_purge(stub, page, app_url):
    _open_off(stub, page, app_url)
    off = page.get_by_test_id('faces-off')
    expect(off).to_contain_text('Face recognition is off')
    expect(off).to_contain_text(SENTENCE_FACES_OFF_LIBRARY)
    expect(page.get_by_test_id('faces-off-settings')).to_be_visible()
    expect(page.get_by_test_id('faces-off-purge')).to_be_visible()
    for hidden in ('grouping-status', 'review-banner', 'people-select'):
        expect(page.get_by_test_id(hidden)).to_have_count(0)
    # The counts are never asked for beside a list the server refused.
    assert not [p for m, p, _ in stub.calls if p.endswith('/people/review_counts')]
    stub.assert_fail_closed()


def test_a_server_that_has_recognition_off_offers_no_switch(stub, page, app_url):
    _open_off(stub, page, app_url, server=True)
    expect(page.get_by_test_id('faces-off')).to_contain_text(SENTENCE_FACES_OFF_SERVER)
    expect(page.get_by_test_id('faces-off-settings')).to_have_count(0)
    expect(page.get_by_test_id('faces-off-purge')).to_be_visible()
    stub.assert_fail_closed()


def test_the_purge_counts_first_then_confirms_with_the_count(stub, page, app_url):
    v = _open_off(stub, page, app_url)
    faces = sum(len(p.faces) for p in v.people.people.values())
    page.get_by_test_id('faces-off-purge').click()
    dialog = page.get_by_role('dialog', name='Remove faces found so far')
    counts = dialog.get_by_test_id('purge-counts')
    expect(counts).to_contain_text(f'{faces:,}')
    assert _purge_calls(stub) == [{'dry_run': True, 'confirm_count': None}]
    dialog.get_by_role('button', name='Remove faces found so far').click()
    expect(page.get_by_text(f'{faces:,} faces are being removed')).to_be_visible()
    assert _purge_calls(stub)[-1] == {'dry_run': False, 'confirm_count': faces}
    assert v.purges == [{'dry_run': False, 'confirm_count': faces}]
    stub.assert_fail_closed()


def test_cancel_and_escape_remove_nothing(stub, page, app_url):
    v = _open_off(stub, page, app_url)
    page.get_by_test_id('faces-off-purge').click()
    dialog = page.get_by_role('dialog', name='Remove faces found so far')
    dialog.get_by_test_id('purge-counts').wait_for(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_role('button', name='Cancel').click()
    expect(dialog).to_have_count(0)
    page.get_by_test_id('faces-off-purge').click()
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog')).to_have_count(0)
    assert v.purges == []
    stub.assert_fail_closed()


def test_a_person_page_shows_the_same_off_state(stub, page, app_url):
    v = serve_viewer9(stub)
    v.turn_faces_off()
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PEOPLE_URL}/{v.people.person("Ana").id}')
    expect(page.get_by_test_id('faces-off')).to_contain_text(SENTENCE_FACES_OFF_LIBRARY)
    stub.assert_fail_closed()


def test_the_off_state_fits_a_phone(stub, page, app_url):
    _open_off(stub, page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    for test_id in ('faces-off-settings', 'faces-off-purge'):
        assert page.get_by_test_id(test_id).bounding_box()['height'] >= 44
    stub.assert_fail_closed()


def test_the_banner_links_to_the_review_of_the_named_person(stub, page, app_url):
    v = serve_viewer9(stub)
    ana = v.people.person('Ana')
    v.review['review_person_id'] = ana.id
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PEOPLE_URL}')
    link = page.get_by_test_id('review-open')
    expect(link).to_have_attribute('href', re.compile(rf'/people/{ana.id}/review$'))
    link.click()
    expect(page).to_have_url(re.compile(rf'/people/{ana.id}/review$'))
    stub.assert_fail_closed()


def test_the_banner_has_no_link_without_a_named_person(stub, page, app_url):
    v = serve_viewer9(stub)
    v.review['review_person_id'] = None
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PEOPLE_URL}')
    expect(page.get_by_test_id('review-banner')).to_be_visible()
    expect(page.get_by_test_id('review-open')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_faces_settings_offer_the_purge_only_while_off(stub, page, app_url):
    data = serve_calendar(stub)
    serve_ranking(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/settings')
    expect(page.get_by_test_id('setting-faces-enabled')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('setting-faces-purge')).to_have_count(0)
    page.get_by_test_id('setting-faces-enabled').uncheck()
    expect(page.get_by_test_id('setting-faces-purge')).to_be_visible()
    assert data.settings['faces_enabled'] is False
    stub.assert_fail_closed()
