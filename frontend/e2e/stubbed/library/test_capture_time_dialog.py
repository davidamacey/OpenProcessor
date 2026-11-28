"""The capture-time dialog: the server's dry run shows what a change would do before anything
is written, Apply records it and offers Undo, and the info panel says the time is now yours."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, viewport=DESKTOP):
    v = serve_viewer(stub)
    page.set_viewport_size(viewport)
    first = v.lib.months[0].key
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 3)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return v, photo_id(first, 3)


def _open_dialog(page):
    if page.viewport_size['width'] < 768:
        page.get_by_test_id('viewer-info-toggle').click()
    page.get_by_test_id('edit-time').click()
    dialog = page.get_by_role('dialog', name='Change capture time')
    expect(dialog).to_be_visible()
    return dialog


def _capture_posts(stub):
    return [c for c in stub.calls if c[0] == 'POST' and c[1].endswith('/media/capture_time')]


def test_the_dry_run_shows_what_changes_before_anything_is_written(stub, page, app_url):
    _, image_id = _open(stub, page, app_url)
    with expect_handled(page, lambda r: r.method == 'POST' and 'capture_time' in r.url):
        dialog = _open_dialog(page)
    preview = dialog.get_by_test_id('edit-preview')
    expect(preview.get_by_test_id('edit-preview-count')).to_contain_text('This changes 1 photo')
    expect(preview.get_by_test_id('edit-sample')).to_contain_text(
        re.compile(r'Capture time:\s*Dec 25, 2024, 12:00:00 PM\s*to\s*Dec 25, 2024, 1:00:00 PM')
    )
    posts = _capture_posts(stub)
    assert len(posts) == 1
    assert posts[0][2] == {
        'selection': {'media_ids': [image_id], 'filter': None},
        'shift_minutes': 60,
        'set_offset_minutes': None,
        'set_taken_local': None,
        'dry_run': True,
    }


def test_apply_writes_once_and_the_time_is_now_yours(stub, page, app_url):
    v, image_id = _open(stub, page, app_url)
    dialog = _open_dialog(page)
    apply = dialog.get_by_test_id('edit-apply')
    expect(apply).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    with expect_handled(
        page,
        lambda r: (
            r.method == 'POST' and 'capture_time' in r.url and r.post_data_json['dry_run'] is False
        ),
    ):
        apply.click()
    expect(dialog).to_have_count(0)
    writes = [c for c in _capture_posts(stub) if c[2]['dry_run'] is False]
    assert len(writes) == 1
    assert v.edits[image_id]['taken_local'] == '2024-12-25T13:00:00'
    expect(page.get_by_text('Capture time changed for 1 photo')).to_be_visible()
    expect(page.get_by_test_id('info-time')).to_contain_text('1:00:00 PM')
    expect(page.get_by_test_id('info-source').filter(has_text='Set by you')).to_have_count(1)


def test_undo_in_the_toast_takes_the_change_back(stub, page, app_url):
    v, image_id = _open(stub, page, app_url)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('edit-apply')).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('edit-apply').click()
    undo = page.get_by_role('button', name='Undo')
    expect(undo).to_be_visible()
    with expect_handled(page, lambda r: r.method == 'POST' and '/undo' in r.url):
        undo.click()
    expect(page.get_by_text('Undone')).to_be_visible()
    assert v.edits[image_id] == {}
    expect(page.get_by_test_id('info-time')).to_have_text(re.compile(r'12:00:00 PM'))


def test_apply_waits_for_a_valid_change_and_says_why(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _open_dialog(page)
    dialog.get_by_label('Hours').fill('0')
    apply = dialog.get_by_test_id('edit-apply')
    expect(apply).to_be_disabled()
    expect(apply).to_have_attribute('title', 'Fill in the fields first')
    expect(dialog.get_by_test_id('edit-preview-idle')).to_have_text(
        'Enter how far to move the time to see what this will change.'
    )


def test_earlier_by_days_hours_and_minutes(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _open_dialog(page)
    dialog.get_by_role('radio', name='Earlier').click()
    dialog.get_by_label('Days').fill('1')
    dialog.get_by_label('Hours').fill('2')
    dialog.get_by_label('Minutes').fill('30')
    expect(dialog.get_by_test_id('edit-sample')).to_contain_text(
        'Dec 24, 2024, 9:30:00 AM', timeout=ACTION_TIMEOUT_MS
    )
    assert _capture_posts(stub)[-1][2]['shift_minutes'] == -(1440 + 120 + 30)


def test_set_the_time_sends_the_clock_time_with_seconds(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _open_dialog(page)
    dialog.get_by_role('radio', name='Set the time', exact=True).click()
    dialog.get_by_label('Date and time').fill('2024-12-26T08:30')
    expect(dialog.get_by_test_id('edit-sample')).to_contain_text(
        'Dec 26, 2024, 8:30:00 AM', timeout=ACTION_TIMEOUT_MS
    )
    assert _capture_posts(stub)[-1][2]['set_taken_local'] == '2024-12-26T08:30:00'


def test_set_the_time_zone_sends_the_offset(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _open_dialog(page)
    dialog.get_by_role('radio', name='Set the time zone').click()
    dialog.get_by_label('Time zone').select_option(label='UTC+01:00')
    expect(dialog.get_by_test_id('edit-sample')).to_contain_text(
        'Time zone', timeout=ACTION_TIMEOUT_MS
    )
    expect(dialog.get_by_test_id('edit-sample')).to_contain_text('UTC+01:00')
    assert _capture_posts(stub)[-1][2]['set_offset_minutes'] == 60


def test_a_refused_dry_run_shows_the_served_reason_and_blocks_apply(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on(
        'POST',
        r'/library/media/capture_time$',
        (422, {'detail': 'Some of these photos are in the Trash.'}),
    )
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('edit-error')).to_have_text(
        'Some of these photos are in the Trash.', timeout=ACTION_TIMEOUT_MS
    )
    expect(dialog.get_by_test_id('edit-apply')).to_be_disabled()


def test_escape_closes_without_writing_and_focus_returns(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('edit-apply')).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(dialog).to_have_count(0)
    expect(page.get_by_test_id('edit-time')).to_be_focused()
    assert [c for c in _capture_posts(stub) if c[2]['dry_run'] is False] == []
    expect(page.get_by_test_id('photo-viewer')).to_be_visible()


def test_the_photo_keys_stay_out_of_the_dialog(stub, page, app_url):
    v, _ = _open(stub, page, app_url)
    dialog = _open_dialog(page)
    expect(dialog.get_by_test_id('edit-apply')).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('edit-apply').focus()
    page.keyboard.press('f')
    page.keyboard.press(']')
    assert not v.favourite
    expect(page).to_have_url(re.compile(r'photo/p202412-00003$'))


def test_at_430_the_dialog_fits_and_apply_is_reachable(stub, page, app_url):
    _open(stub, page, app_url, NARROW)
    dialog = _open_dialog(page)
    apply = dialog.get_by_test_id('edit-apply')
    expect(apply).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    box = apply.bounding_box()
    assert box['x'] >= 0 and box['x'] + box['width'] <= 430
    assert box['height'] >= 40
    assert page.evaluate('document.documentElement.scrollWidth') <= 430
