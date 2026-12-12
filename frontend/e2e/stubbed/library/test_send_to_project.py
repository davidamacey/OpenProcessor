"""Send to project: the bulk bar's More menu opens a dialog on the selection. The server's dry
run says how many photos, objects and classes would be copied; sending is a job that the dialog
follows and ends with what was copied."""

from __future__ import annotations

import re

from collections_stub import PORTUGAL_ID, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from viewer_stub import serve_sends


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, viewport=DESKTOP):
    sends = serve_sends(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return sends


def _select_month(page):
    page.get_by_test_id('select-month').first.click()
    expect(page.get_by_test_id('library-bulk-bar')).to_be_visible()


def _open_dialog(page):
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-send').click()
    dialog = page.get_by_role('dialog', name='Send to project')
    expect(dialog).to_be_visible()
    return dialog


def _sends(stub):
    return [c for c in stub.calls if c[0] == 'POST' and c[1].endswith('/send_to_project')]


def test_the_more_menu_offers_send_to_project_only_with_a_selection(stub, page, app_url):
    _open(stub, page, app_url)
    expect(page.get_by_test_id('library-bulk-bar')).to_have_count(0)
    _select_month(page)
    page.get_by_test_id('bulk-more').click()
    expect(page.get_by_test_id('bulk-send')).to_have_text('Send to project')


def test_the_dialog_shows_the_served_counts_before_anything_is_copied(stub, page, app_url):
    sends = _open(stub, page, app_url)
    _select_month(page)
    first = sends.lib.months[0]
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-project')).to_have_value('cars')
    counts = dialog.get_by_test_id('send-counts')
    expect(counts).to_have_text(
        f'{first.count:,} photos and {first.count * 2:,} objects', timeout=ACTION_TIMEOUT_MS
    )
    expect(dialog.get_by_test_id('send-classes')).to_contain_text('bicycle')
    dry = _sends(stub)[-1][2]
    assert (
        dry['dry_run'] is True
        and dry['target'] == {'slug': 'cars'}
        and dry['include_items'] is True
    )
    assert dry['selection']['buckets'] == [first.key]
    assert sends.jobs == {}
    expect(dialog.get_by_test_id('send-apply')).to_have_text(f'Send {first.count:,} photos')


def test_sending_follows_the_job_and_ends_with_what_was_copied(stub, page, app_url):
    sends = _open(stub, page, app_url)
    _select_month(page)
    first = sends.lib.months[0]
    dialog = _open_dialog(page)
    apply = dialog.get_by_test_id('send-apply')
    expect(apply).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    apply.click()
    done = dialog.get_by_test_id('send-done')
    expect(done).to_contain_text(
        f'Sent {first.count:,} photos and {first.count * 2:,} objects to Street cars.',
        timeout=ACTION_TIMEOUT_MS,
    )
    assert len(sends.jobs) == 1
    # the way into the workspace is a real link, inside the success message
    link = done.get_by_test_id('send-open')
    expect(link).to_have_text('Open Street cars')
    expect(link).to_have_attribute('href', '/p/cars/workspace')
    shot(page, 'send-done', widths=(1440, 430))


def test_a_new_project_is_named_and_made_by_the_send(stub, page, app_url):
    sends = _open(stub, page, app_url)
    _select_month(page)
    dialog = _open_dialog(page)
    dialog.get_by_role('radio', name='A new project').click()
    expect(dialog.get_by_test_id('send-apply')).to_be_disabled()
    dialog.get_by_test_id('send-new-name').fill('Street signs')
    expect(dialog.get_by_test_id('send-new-slug')).to_have_value('street-signs')
    expect(dialog.get_by_test_id('send-counts')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _sends(stub)[-1][2]['target'] == {
        'new': {'slug': 'street-signs', 'display_name': 'Street signs'}
    }
    dialog.get_by_test_id('send-apply').click()
    expect(dialog.get_by_test_id('send-done')).to_contain_text(
        'to Street signs', timeout=ACTION_TIMEOUT_MS
    )
    assert len(sends.jobs) == 1


def test_a_short_name_the_server_would_refuse_is_said_before_sending(stub, page, app_url):
    _open(stub, page, app_url)
    _select_month(page)
    dialog = _open_dialog(page)
    dialog.get_by_role('radio', name='A new project').click()
    dialog.get_by_test_id('send-new-name').fill('Street signs')
    dialog.get_by_test_id('send-new-slug').fill('Bad_Name')
    expect(dialog.get_by_text('The project name must be 2 to 32 characters')).to_be_visible()
    expect(dialog.get_by_test_id('send-apply')).to_be_disabled()


def test_leaving_the_objects_out_changes_the_request_and_the_counts(stub, page, app_url):
    sends = _open(stub, page, app_url)
    _select_month(page)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-classes')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('send-items').uncheck()
    expect(dialog.get_by_test_id('send-counts')).to_have_text(
        f'{sends.lib.months[0].count:,} photos', timeout=ACTION_TIMEOUT_MS
    )
    expect(dialog.get_by_test_id('send-classes')).to_have_count(0)
    assert _sends(stub)[-1][2]['include_items'] is False


def test_a_video_is_counted_as_its_kept_stills_and_their_boxes(stub, page, app_url):
    sends = _open(stub, page, app_url)
    sends.stills, sends.still_boxes = 3, 5
    _select_month(page)
    first = sends.lib.months[0]
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-counts')).to_have_text(
        f'{first.count:,} photos, 3 video stills and {first.count * 2 + 5:,} objects',
        timeout=ACTION_TIMEOUT_MS,
    )
    expect(dialog.get_by_test_id('send-videos-note')).to_be_visible()
    dialog.get_by_test_id('send-apply').click()
    done = page.get_by_test_id('send-done')
    expect(done).to_contain_text('3 video stills', timeout=ACTION_TIMEOUT_MS)
    shot(page, 'send-video-stills-done')


def test_photos_left_out_by_rules_are_counted(stub, page, app_url):
    sends = _open(stub, page, app_url)
    sends.left_out = 5
    _select_month(page)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-left-out')).to_have_text(
        '5 photos left out by your rules.', timeout=ACTION_TIMEOUT_MS
    )


def test_trashed_photos_in_the_selection_are_left_out_and_the_served_count_is_shown(
    stub, page, app_url
):
    sends = _open(stub, page, app_url)
    sends.trashed = 3
    _select_month(page)
    first = sends.lib.months[0]
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-left-out-trashed')).to_have_text(
        '3 photos left out because they are in the trash.', timeout=ACTION_TIMEOUT_MS
    )
    expect(dialog.get_by_test_id('send-counts')).to_contain_text(f'{first.count - 3:,} photos')
    expect(dialog.get_by_test_id('send-left-out')).to_have_count(0)
    sends.trashed = 1
    dialog.get_by_test_id('send-items').uncheck()
    expect(dialog.get_by_test_id('send-left-out-trashed')).to_have_text(
        '1 photo left out because it is in the trash.', timeout=ACTION_TIMEOUT_MS
    )


def test_no_trashed_line_when_the_server_left_none_out(stub, page, app_url):
    _open(stub, page, app_url)
    _select_month(page)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-counts')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(dialog.get_by_test_id('send-left-out-trashed')).to_have_count(0)


def test_a_refused_dry_run_shows_the_served_reason_and_blocks_sending(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on('POST', r'/library/send_to_project$', (409, {'detail': 'That project is archived.'}))
    _select_month(page)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-error')).to_have_text(
        'That project is archived.', timeout=ACTION_TIMEOUT_MS
    )
    expect(dialog.get_by_test_id('send-apply')).to_be_disabled()


def test_a_copy_that_fails_says_so_and_goes_back_to_the_choices(stub, page, app_url):
    sends = _open(stub, page, app_url)
    sends.job_error = 'The target project ran out of room.'
    _select_month(page)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-apply')).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('send-apply').click()
    expect(dialog.get_by_test_id('send-failed')).to_have_text(
        'The target project ran out of room.', timeout=ACTION_TIMEOUT_MS
    )
    dialog.get_by_role('button', name='Back to the choices').click()
    expect(dialog.get_by_test_id('send-project')).to_be_visible()


def test_a_selection_of_single_photos_is_counted(stub, page, app_url):
    _open(stub, page, app_url)
    page.get_by_test_id('photo-tile-box').nth(0).hover()
    page.get_by_test_id('photo-tile-box').nth(0).get_by_role(
        'button', name=re.compile('Select')
    ).click()
    page.get_by_test_id('photo-tile-box').nth(1).hover()
    page.get_by_test_id('photo-tile-box').nth(1).get_by_role(
        'button', name=re.compile('Select')
    ).click()
    expect(page.get_by_test_id('bulk-count')).to_have_text('2 photos selected')
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-counts')).to_have_text(
        '2 photos and 4 objects', timeout=ACTION_TIMEOUT_MS
    )


def test_escape_closes_without_sending_and_nothing_stays_mounted(stub, page, app_url):
    sends = _open(stub, page, app_url)
    _select_month(page)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-counts')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('send-dialog')).to_have_count(0)
    assert sends.jobs == {}
    expect(page.get_by_test_id('library-bulk-bar')).to_be_visible()


def test_at_430_the_dialog_fits_and_send_is_reachable(stub, page, app_url):
    _open(stub, page, app_url, NARROW)
    _select_month(page)
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-send').click()
    dialog = page.get_by_role('dialog', name='Send to project')
    apply = dialog.get_by_test_id('send-apply')
    expect(apply).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    box = apply.bounding_box()
    assert box['x'] >= 0 and box['x'] + box['width'] <= 430 and box['height'] >= 40
    assert page.evaluate('document.documentElement.scrollWidth') <= 430


def test_an_album_list_sends_its_own_selection_with_its_filter(stub, page, app_url):
    """Every list screen shares the Photos list, so the bar's Send reaches an album's photos too."""
    serve_collections(stub)
    serve_sends(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/albums/{PORTUGAL_ID}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    _select_month(page)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('send-counts')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dry = _sends(stub)[-1][2]
    assert dry['selection']['buckets'] and dry['selection']['filter']['album'] == PORTUGAL_ID
