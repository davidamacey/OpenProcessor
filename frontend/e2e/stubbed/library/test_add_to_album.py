"""Add to album: the bulk bar's More menu opens a picker on the selection. It lists the albums you fill by hand
(not Favorites), or makes a new one by its name; the photos go to the end of the album and the toast says how
many, with Undo."""

from __future__ import annotations

from collections_stub import FAVOURITES_ID, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open_dialog(stub, page, app_url, viewport=DESKTOP):
    c = serve_collections(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-album').click()
    dialog = page.get_by_role('dialog', name='Add to album')
    expect(dialog).to_be_visible()
    return c, dialog


def test_the_more_menu_offers_add_to_album_with_a_selection(stub, page, app_url):
    serve_collections(stub)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('bulk-more').click()
    expect(page.get_by_test_id('bulk-album')).to_have_text('Add to album')


def test_the_selection_is_added_to_the_chosen_album_with_undo(stub, page, app_url):
    c, dialog = _open_dialog(stub, page, app_url)
    apply = dialog.get_by_test_id('add-album-apply')
    expect(apply).to_be_disabled()
    dialog.get_by_test_id('add-album-choice-input').click()
    options = page.get_by_role('option')
    expect(options.filter(has_text='Family')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(options.filter(has_text='Favorites')).to_have_count(0)
    options.filter(has_text='Family').click()
    apply.click()
    first = c.lib.months[0].count
    expect(page.get_by_text(f'{first} photos added to Family')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('button', name='Undo')).to_be_visible()
    expect(dialog).to_have_count(0)
    (method, album_id, body) = wait_for_write(page, c.writes, lambda w: w[0] == 'ADD')
    assert (method, album_id) == ('ADD', 'a-family')
    assert body['selection']['buckets'] and body['dry_run'] is False
    assert FAVOURITES_ID not in {w[1] for w in c.writes}
    stub.assert_fail_closed()


def test_a_new_album_is_made_by_name_and_the_photos_go_into_it(stub, page, app_url):
    c, dialog = _open_dialog(stub, page, app_url)
    dialog.get_by_test_id('add-album-new').click()
    dialog.get_by_test_id('add-album-new-name').fill('Winter 2026')
    dialog.get_by_test_id('add-album-apply').click()
    first = c.lib.months[0].count
    expect(page.get_by_text(f'{first} photos added to Winter 2026')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert [w[0] for w in c.writes[-2:]] == ['POST', 'ADD']
    assert c.writes[-2][2]['title'] == 'Winter 2026'
    wait_for_write(page, c.writes, lambda w: w[1].startswith('a-new-'))
    stub.assert_fail_closed()


def test_the_dialog_fits_430_px(stub, page, app_url):
    _c, dialog = _open_dialog(stub, page, app_url, NARROW)
    box = dialog.bounding_box()
    assert box is not None and box['x'] >= 0 and box['x'] + box['width'] <= NARROW['width']
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
