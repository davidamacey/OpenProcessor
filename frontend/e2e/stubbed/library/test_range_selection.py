"""Selecting photos: the check on a tile, a click while selecting, Shift for a range (across
months not loaded: they go to the server as month keys, never as ids), a month's Select, and
the bulk bar with its count, its acts, the served message and Undo."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id, serve_library, serve_writes


def _open(stub, page, app_url, viewport=None, **sizes):
    lib = serve_library(stub, **sizes)
    serve_writes(stub, lib)
    page.set_viewport_size(viewport or {'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return lib


def _tile(page, image_id):
    return page.locator(f'[data-image-id="{image_id}"]')


def _check(page, image_id):
    return page.locator(
        f'[data-testid=photo-tile-box]:has([data-image-id="{image_id}"])'
    ).get_by_test_id('photo-check')


def _sent(stub, path):
    return [body for method, p, body in stub.calls if method == 'POST' and p.endswith(path)]


def test_check_then_click_then_shift_click_select_a_range(stub, page, app_url):
    lib = _open(stub, page, app_url)
    key = lib.months[0].key
    expect(page.get_by_test_id('library-bulk-bar')).to_have_count(0)
    _check(page, photo_id(key, 0)).click()
    expect(page.get_by_test_id('bulk-count')).to_have_text('1 photo selected')
    _tile(page, photo_id(key, 2)).click()
    expect(page.get_by_test_id('bulk-count')).to_have_text('2 photos selected')
    _tile(page, photo_id(key, 6)).click(modifiers=['Shift'])
    expect(page.get_by_test_id('bulk-count')).to_have_text('6 photos selected')
    # The range runs from the last photo turned on (2) to 6; 0 stays, 1 and 7 are not in it.
    for i in (0, 2, 3, 4, 5, 6):
        expect(_tile(page, photo_id(key, i))).to_have_attribute('data-selected', 'true')
    for i in (1, 7):
        expect(_tile(page, photo_id(key, i))).not_to_have_attribute('data-selected', 'true')
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('library-bulk-bar')).to_have_count(0)


def test_a_range_over_months_is_one_write_with_one_undo(stub, page, app_url):
    lib = _open(stub, page, app_url, total=20_000, n_months=40)
    first = lib.months[0].key
    _check(page, photo_id(first, 0)).click()
    bar = page.get_by_test_id('timeline-scrubber')
    bar.focus()
    page.keyboard.press('PageDown')
    target = lib.months[12]
    tile = _tile(page, photo_id(target.key, 0))
    tile.wait_for(timeout=ACTION_TIMEOUT_MS)
    tile.click(modifiers=['Shift'])
    expected = lib.months[0].count + sum(m.count for m in lib.months[1:12]) + 1
    expect(page.get_by_test_id('bulk-count')).to_have_text(f'{expected:,} photos selected')
    page.get_by_test_id('bulk-favourite').click()
    expect(page.get_by_text(f'{expected:,} photos added to favorites')).to_be_visible()
    # The single photos and the months are one request, so one operation and one undo.
    bodies = _sent(stub, '/library/photos/annotations')
    assert len(bodies) == 1, bodies
    selection = bodies[0]['selection']
    assert selection['buckets'] == [m.key for m in lib.months[1:12]]
    assert len(selection['image_ids']) == lib.months[0].count + 1
    assert selection['filter'] is not None
    assert bodies[0]['set']['favourite'] is True
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible()
    assert len(_sent(stub, '/undo')) == 1


def test_a_month_heading_selects_the_month_and_trash_offers_undo(stub, page, app_url):
    lib = _open(stub, page, app_url)
    month = lib.months[0]
    page.get_by_role('button', name=f'Select month, all of {month.label}').click()
    expect(page.get_by_test_id('bulk-count')).to_have_text(f'{month.count} photos selected')
    page.get_by_test_id('bulk-trash').click()
    expect(page.get_by_text(f'{month.count} photos moved to trash')).to_be_visible()
    expect(page.get_by_test_id('library-bulk-bar')).to_have_count(0)
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible()
    assert len(_sent(stub, '/undo')) == 1


def test_the_more_menu_lists_its_acts(stub, page, app_url):
    lib = _open(stub, page, app_url)
    _check(page, photo_id(lib.months[0].key, 0)).click()
    page.get_by_test_id('bulk-more').click()
    expect(page.get_by_role('menuitem')).to_have_text(
        [
            'Add to album',
            'Remove from favorites',
            'Mark as pick',
            'Mark as reject',
            'Clear pick or reject',
            'Archive',
            'Hide',
            'Send to project',
            'Move to locked folder',
            'Download as zip',
            'Analyze videos again with...',
            'Make a book or calendar',
        ]
    )
    page.get_by_role('menuitem', name='Mark as reject').click()
    expect(page.get_by_text('1 photo marked as rejects')).to_be_visible()
    assert _sent(stub, '/library/photos/annotations')[-1]['set']['pick'] == 'reject'


def test_the_bar_sits_at_the_bottom_at_430(stub, page, app_url):
    lib = _open(stub, page, app_url, viewport={'width': 430, 'height': 900})
    _check(page, photo_id(lib.months[0].key, 0)).click(force=True)
    bar = page.get_by_test_id('library-bulk-bar').bounding_box()
    assert bar['y'] + bar['height'] >= 899, bar
    trash = page.get_by_test_id('bulk-trash').bounding_box()
    assert trash['height'] >= 44, trash


def test_the_month_button_says_select_month_and_its_name_starts_with_that_text(stub, page, app_url):
    lib = _open(stub, page, app_url)
    button = page.get_by_test_id('select-month').first
    expect(button).to_have_text('Select month')
    name = button.get_attribute('aria-label')
    assert name.startswith('Select month')
    assert lib.months[0].label in name
    button.click()
    expect(button).to_have_text('Deselect month')
    assert button.get_attribute('aria-label').startswith('Deselect month')
