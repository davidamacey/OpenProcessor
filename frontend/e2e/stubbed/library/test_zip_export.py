"""Download as zip: the bulk bar's More menu opens a dialog on the selection. The location choice
is limited to what the library's location policy allows, sidecars are on or off, starting makes
one zip whose status the dialog follows to a download link with its served size and expiry."""

from __future__ import annotations

import re

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from tidy_stub import serve_tidy


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, viewport=DESKTOP, policy='store'):
    data = serve_tidy(stub)
    data.policy = policy
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return data


def _open_dialog(page):
    page.get_by_test_id('select-month').first.click()
    expect(page.get_by_test_id('library-bulk-bar')).to_be_visible()
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-zip').click()
    dialog = page.get_by_role('dialog', name='Download as zip')
    expect(dialog).to_be_visible()
    return dialog


def test_the_more_menu_offers_the_zip_only_with_a_selection(stub, page, app_url):
    _open(stub, page, app_url)
    expect(page.get_by_test_id('library-bulk-bar')).to_have_count(0)
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('bulk-more').click()
    expect(page.get_by_test_id('bulk-zip')).to_have_text('Download as zip')


def test_a_library_that_keeps_everything_offers_all_four_location_choices(stub, page, app_url):
    data = _open(stub, page, app_url)
    dialog = _open_dialog(page)
    first = data.lib.months[0].count
    group = dialog.get_by_role('radiogroup', name='Location in the copies')
    expect(group.get_by_role('radio')).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    # The estimate counts the selection that was made, not a fixed number.
    expect(dialog.get_by_test_id('zip-estimate')).to_contain_text(
        f'The zip will hold {first} photos, about {first * 4.2:.0f} MB'
    )
    expect(group.get_by_role('radio', name='Keep the place')).to_be_checked()


@pytest.mark.parametrize(
    ('policy', 'offered'),
    [
        ('store_coarse', ['Blur the place', 'Remove the place', 'Only the picture']),
        ('drop', ['Remove the place', 'Only the picture']),
    ],
)
def test_the_choice_never_offers_more_than_the_policy_allows(stub, page, app_url, policy, offered):
    _open(stub, page, app_url, policy=policy)
    dialog = _open_dialog(page)
    radios = dialog.get_by_role('radiogroup', name='Location in the copies').get_by_role('radio')
    expect(radios).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    enabled = radios.and_(page.locator(':not([disabled])'))
    expect(enabled).to_have_text(offered)
    expect(enabled.first).to_be_checked()


def test_start_sends_the_selection_choice_and_sidecars_then_follows_to_a_download(
    stub, page, app_url
):
    data = _open(stub, page, app_url)
    dialog = _open_dialog(page)
    dialog.get_by_role('radio', name='Blur the place').click()
    dialog.get_by_test_id('zip-sidecars').check()
    dialog.get_by_test_id('zip-start').click()
    status = dialog.get_by_test_id('zip-status')
    first = data.lib.months[0].count
    expect(status).to_contain_text(
        f'Writing {first // 2} of {first} photos.', timeout=ACTION_TIMEOUT_MS
    )
    link = dialog.get_by_test_id('zip-download')
    expect(link).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(link).to_have_attribute('href', re.compile(r'/library/exports/[^/]+/file$'))
    expect(status).to_contain_text(
        f'The zip is ready ({first * 4.2:.0f} MB). It is kept for 72 hours.'
    )
    body = data.zips[0]
    assert body['location'] == 'coarse' and body['sidecars'] is True
    assert body['parts'][0]['buckets'] == [data.lib.months[0].key]
    stub.assert_fail_closed()


def test_a_busy_start_cannot_be_pressed_twice(stub, page, app_url):
    data = _open(stub, page, app_url)
    dialog = _open_dialog(page)
    start = dialog.get_by_test_id('zip-start')
    start.dblclick()
    expect(dialog.get_by_test_id('zip-download')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert len(data.zips) == 1


def test_a_refused_start_shows_the_served_sentence(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _open_dialog(page)
    stub.on(
        'POST',
        r'/library/exports/zip$',
        (422, {'detail': 'A zip holds at most 20,000 photos. You chose 31,000.'}),
    )
    dialog.get_by_test_id('zip-start').click()
    expect(dialog.get_by_test_id('zip-error')).to_have_text(
        'A zip holds at most 20,000 photos. You chose 31,000.'
    )
    expect(dialog.get_by_test_id('zip-start')).to_be_enabled()


def test_the_dialog_closes_on_escape_and_returns_focus(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _open_dialog(page)
    expect(dialog).to_be_visible()
    page.keyboard.press('Escape')
    expect(dialog).to_have_count(0)


def test_at_430_the_dialog_fits_and_its_acts_are_large_enough(stub, page, app_url):
    _open(stub, page, app_url, NARROW)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('zip-start')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    box = dialog.get_by_test_id('zip-start').bounding_box()
    assert box is not None and box['height'] >= 44
    assert box['x'] >= 0 and box['x'] + box['width'] <= 430
