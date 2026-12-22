"""The moved-aside files on the clean-up page and the Quarantine setting: the served sentence and
refusals, each file with its served state (and "ready for you to delete" once the days have
passed), Restore with Undo, and the setting's served refusal when the folders are read-only."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from tidy_stub import SENTENCE_READ_ONLY, serve_tidy


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
CLEANUP = f'{LIBRARY_URL}/cleanup'
SETTINGS = f'{LIBRARY_URL}/settings'


def _open(page, app_url, path=CLEANUP, viewport=DESKTOP, ready='quarantine-row'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_each_moved_file_shows_its_served_state(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', name='Moved aside')).to_be_visible()
    expect(page.get_by_test_id('quarantine-sentence')).to_have_text(
        'Files are moved into a hidden folder of their source and never deleted.'
    )
    states = page.get_by_test_id('quarantine-state')
    # The list is a feed of every moved file; only the rows near the screen are in the page.
    first = page.get_by_role('feed', name='Files moved aside').get_by_role('article').first
    expect(first).to_have_attribute('aria-setsize', '5')
    expect(states.nth(0)).to_have_text('Ready for you to delete')
    expect(states.nth(2)).to_have_text('Held for 30 days')


def test_served_refusals_of_a_move_are_listed(stub, page, app_url):
    serve_tidy(stub, many=True)
    _open(page, app_url)
    expect(page.get_by_test_id('quarantine-refusals')).to_contain_text(
        'IMG_0007.JPG was not moved: its folder is read-only.'
    )


def test_restore_puts_one_file_back_and_undo_calls_the_operation_undo(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    first = data.quarantine['items'][0]['item_id']
    page.get_by_test_id('quarantine-restore').first.click()
    expect(page.get_by_text('1 file restored')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.restored == [[first]]
    expect(
        page.get_by_role('feed', name='Files moved aside').get_by_role('article').first
    ).to_have_attribute('aria-setsize', '4')
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Restore undone')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.undone == ['op-tidy-1']
    stub.assert_fail_closed()


def test_the_section_is_absent_when_there_is_no_quarantine(stub, page, app_url):
    serve_tidy(stub, quarantine=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CLEANUP}')
    expect(page.get_by_test_id('cleanup-category').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('quarantine-section')).to_have_count(0)


def test_the_setting_applies_at_once_against_the_revision_and_can_be_undone(stub, page, app_url):
    data = serve_tidy(stub, quarantine=False)
    _open(page, app_url, SETTINGS, ready='setting-quarantine')
    page.get_by_test_id('setting-quarantine').check()
    expect(page.get_by_text('Moving files aside is on')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.settings['quarantine'] is True
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('setting-quarantine')).not_to_be_checked(timeout=ACTION_TIMEOUT_MS)
    assert data.settings['quarantine'] is False


def test_a_read_only_folder_shows_the_served_refusal_and_leaves_the_switch_off(stub, page, app_url):
    data = serve_tidy(stub, quarantine=False)
    data.quarantine['read_only'] = True
    _open(page, app_url, SETTINGS, ready='setting-quarantine')
    # click, not check(): the switch goes back to off the moment the refusal arrives, and check()
    # fails when it sees the box not stay on.
    page.get_by_test_id('setting-quarantine').click()
    expect(page.get_by_test_id('settings-error')).to_contain_text(SENTENCE_READ_ONLY)
    expect(page.get_by_test_id('setting-quarantine')).not_to_be_checked()


def test_the_days_setting_saves_on_change_and_reads_its_help_from_the_server(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url, SETTINGS, ready='setting-quarantine')
    expect(page.get_by_test_id('quarantine-help')).to_have_text(
        'Files are moved into a hidden folder of their source and never deleted.'
    )
    days = page.get_by_test_id('setting-quarantine-days')
    days.fill('45')
    days.press('Enter')
    expect(page.get_by_text('Files are held for 45 days')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.settings['quarantine_days'] == 45


def test_the_readable_folder_tree_section(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url, SETTINGS, ready='setting-storage-tree')
    expect(page.get_by_role('heading', name='Readable folder tree')).to_be_visible()
    expect(page.get_by_test_id('storage-tree-help')).to_have_text(
        'Share the tree read-only: its files are the originals.'
    )
    page.get_by_test_id('setting-storage-tree').check()
    expect(page.get_by_text('The readable folder tree is on')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_test_id('storage-tree-build').click()
    expect(page.get_by_text('Building the readable folder tree')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('followed-job')).to_have_text(
        'Readable folder tree finished', timeout=ACTION_TIMEOUT_MS
    )
    assert data.builds == 1
    stub.assert_fail_closed()


def test_the_settings_page_has_no_sideways_scroll_at_430(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url, SETTINGS, NARROW, ready='setting-quarantine')
    assert (
        page.evaluate('document.documentElement.scrollWidth - document.documentElement.clientWidth')
        <= 0
    )
