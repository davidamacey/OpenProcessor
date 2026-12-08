"""Restoring a copy on stub data: the dialog with the served words, the button that waits for the
served phrase, the flow from the dialog to the maintenance screen and back to the page with the
kept database, undo and delete the old library, and the same by keyboard alone."""

from __future__ import annotations

import re

import pytest
from backup_stub import URL, restore_script, serve_backup
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
LONG = ACTION_TIMEOUT_MS * 2


def _open(page, app_url, viewport=DESKTOP, ready='backup-target'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _listed_date(page):
    # The date the list shows on the first copy: the dialog names the copy the same way.
    return page.get_by_test_id('restore-point').first.locator('p').first.inner_text().strip()


def _restore_off(page):
    return page.get_by_test_id('restore-start').get_attribute('aria-disabled') == 'true'


@VIEWPORTS
def test_the_dialog_shows_the_served_summary_estimate_loss_and_what_happens_meanwhile(
    stub, page, app_url, viewport
):
    data = serve_backup(stub)
    _open(page, app_url, viewport)
    page.get_by_test_id('restore-open').first.click()
    dialog = page.get_by_test_id('restore-dialog')
    point = data.points[0]
    expect(dialog).to_contain_text(f'Restore the copy of {_listed_date(page)}')
    expect(dialog).not_to_contain_text(point['label'])
    expect(page.get_by_test_id('restore-phrase')).to_have_text('restore')
    expect(dialog).to_contain_text(point['summary'])
    expect(page.get_by_test_id('restore-estimate')).to_contain_text(
        f'About {point["estimate_minutes"]} minutes'
    )
    expect(page.get_by_test_id('restore-lost')).to_contain_text('Lost by restoring')
    expect(page.get_by_test_id('restore-lost')).to_contain_text(point['lost_by_restoring'])
    expect(page.get_by_test_id('restore-while')).to_contain_text(point['while_running'])
    shot(page, 'backup-restore-dialog', widths=(viewport['width'],))
    stub.assert_fail_closed()


def test_the_button_waits_for_the_served_phrase(stub, page, app_url):
    data = serve_backup(stub)
    _open(page, app_url)
    page.get_by_test_id('restore-open').first.click()
    field = page.get_by_test_id('restore-confirm-input')
    phrase = data.points[0]['confirm_phrase']
    assert _restore_off(page)
    field.fill(phrase[:-1])
    assert _restore_off(page)
    field.fill(phrase)
    assert not _restore_off(page)
    assert data.writes == []
    stub.assert_fail_closed()


def test_restoring_goes_from_the_dialog_to_the_maintenance_screen_and_back(stub, page, app_url):
    data = serve_backup(stub)
    data.maintenance_script = restore_script()
    _open(page, app_url)
    page.get_by_test_id('restore-open').first.click()
    page.get_by_test_id('restore-confirm-input').fill(data.points[0]['confirm_phrase'])
    page.get_by_test_id('restore-start').click()
    assert data.writes[0] == (
        'restore',
        {
            'target_id': data.targets[0]['target_id'],
            'run_id': data.points[0]['run_id'],
            'confirm': data.points[0]['confirm_phrase'],
        },
    )
    screen = page.get_by_test_id('maintenance-screen')
    expect(screen).to_be_visible(timeout=LONG)
    expect(screen).to_contain_text('Putting your library back')
    expect(screen).to_contain_text('Step 6 of 11')
    shot(page, 'backup-maintenance-offline', widths=(1440, 430))
    expect(screen).to_have_count(0, timeout=LONG)
    expect(page.get_by_test_id('kept-database')).to_be_visible(timeout=LONG)
    stub.assert_fail_closed()


def test_a_wrong_phrase_never_reaches_the_server(stub, page, app_url):
    data = serve_backup(stub)
    _open(page, app_url)
    page.get_by_test_id('restore-open').first.click()
    page.get_by_test_id('restore-confirm-input').fill('not the phrase')
    page.get_by_test_id('restore-start').click(force=True)
    assert data.writes == []
    expect(page.get_by_test_id('restore-dialog')).to_be_visible()
    stub.assert_fail_closed()


def test_a_refusal_of_the_server_is_shown_as_served(stub, page, app_url):
    data = serve_backup(stub)
    data.points[0]['confirm_phrase'] = 'The phrase the dialog shows'
    served = data.points[0]['confirm_phrase']
    _open(page, app_url)
    page.get_by_test_id('restore-open').first.click()
    page.get_by_test_id('restore-confirm-input').fill(served)
    data.points[0]['confirm_phrase'] = 'A phrase that changed on the server'
    page.get_by_test_id('restore-start').click()
    expect(page.get_by_test_id('restore-error')).to_have_text(
        'The text you typed is not the one this copy asks for.'
    )
    expect(page.get_by_test_id('restore-dialog')).to_be_visible()
    stub.assert_fail_closed()


def test_restoring_works_by_keyboard_alone(stub, page, app_url):
    data = serve_backup(stub)
    data.maintenance_script = restore_script()
    _open(page, app_url)
    page.get_by_test_id('restore-open').first.focus()
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('restore-dialog')).to_be_visible()
    page.keyboard.press('Tab')
    expect(page.get_by_test_id('restore-confirm-input')).to_be_focused()
    page.keyboard.type(data.points[0]['confirm_phrase'])
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('maintenance-screen')).to_be_visible(timeout=LONG)
    stub.assert_fail_closed()


def test_escape_closes_the_dialog_and_returns_the_focus(stub, page, app_url):
    serve_backup(stub)
    _open(page, app_url)
    opener = page.get_by_test_id('restore-open').first
    opener.focus()
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('restore-dialog')).to_be_visible()
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('restore-dialog')).to_have_count(0)
    expect(opener).to_be_focused()
    stub.assert_fail_closed()


@VIEWPORTS
def test_the_kept_database_is_shown_with_its_served_words(stub, page, app_url, viewport):
    data = serve_backup(stub, kept=True)
    _open(page, app_url, viewport, ready='kept-database')
    expect(page.get_by_test_id('kept-database')).to_contain_text(data.kept['sentence'])
    shot(page, 'backup-kept-database', widths=(viewport['width'],))
    stub.assert_fail_closed()


def test_undoing_the_restore_asks_once_then_hands_over_to_the_maintenance_screen(
    stub, page, app_url
):
    data = serve_backup(stub, kept=True)
    data.maintenance_script = restore_script()
    _open(page, app_url, ready='kept-database')
    page.get_by_test_id('kept-undo').click()
    expect(page.get_by_test_id('kept-dialog')).to_contain_text(data.kept['undo_message'])
    assert ('undo', None) not in data.writes
    page.get_by_test_id('kept-confirm').click()
    expect(page.get_by_test_id('maintenance-screen')).to_be_visible(timeout=LONG)
    assert ('undo', None) in data.writes
    stub.assert_fail_closed()


def test_deleting_the_old_library_asks_once_and_the_banner_goes(stub, page, app_url):
    data = serve_backup(stub, kept=True)
    _open(page, app_url, ready='kept-database')
    discard = page.get_by_test_id('kept-discard')
    expect(discard).to_have_text('Delete the old library')
    expect(discard).not_to_have_class(re.compile(r'btn-danger'))
    discard.click()
    dialog = page.get_by_test_id('kept-dialog')
    expect(dialog.get_by_role('heading')).to_have_text('Delete the old library')
    expect(dialog).to_contain_text(data.kept['discard_message'])
    expect(page.get_by_test_id('kept-confirm')).to_have_text('Delete the old library')
    page.get_by_test_id('kept-confirm').click()
    expect(page.get_by_test_id('kept-database')).to_have_count(0, timeout=LONG)
    assert ('discard', None) in data.writes
    stub.assert_fail_closed()
