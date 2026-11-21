"""The library's keys: the arrows move the focus from photo to photo in the served order and to
the nearest photo of the row above or below, and leave the keys alone outside the grid."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id, serve_library, serve_writes


def _open(stub, page, app_url):
    lib = serve_library(stub)
    serve_writes(stub, lib)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return lib


def _focused(page) -> str | None:
    return page.evaluate('document.activeElement?.dataset?.imageId ?? null')


def test_arrows_walk_the_photos(stub, page, app_url):
    lib = _open(stub, page, app_url)
    first = lib.months[0].key
    page.keyboard.press('ArrowRight')
    assert _focused(page) == photo_id(first, 0)
    page.keyboard.press('ArrowRight')
    assert _focused(page) == photo_id(first, 1)
    page.keyboard.press('ArrowLeft')
    assert _focused(page) == photo_id(first, 0)
    top = page.locator(f'[data-image-id="{photo_id(first, 0)}"]').bounding_box()['y']
    page.keyboard.press('ArrowDown')
    below = page.locator(f'[data-image-id="{_focused(page)}"]').bounding_box()['y']
    assert below > top
    page.keyboard.press('ArrowUp')
    assert _focused(page) == photo_id(first, 0)


def test_enter_opens_the_focused_photo(stub, page, app_url):
    lib = _open(stub, page, app_url)
    page.keyboard.press('ArrowRight')
    page.keyboard.press('Enter')
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/photo/{photo_id(lib.months[0].key, 0)}')


def test_arrows_outside_the_grid_are_left_alone(stub, page, app_url):
    _open(stub, page, app_url)
    page.get_by_test_id('sidebar-nav').get_by_role('link').first.focus()
    page.keyboard.press('ArrowRight')
    assert _focused(page) is None


def test_space_shift_arrows_and_keys_act_on_the_selection(stub, page, app_url):
    lib = _open(stub, page, app_url)
    first = lib.months[0].key
    page.keyboard.press('ArrowRight')
    page.keyboard.press(' ')
    expect(page.get_by_test_id('bulk-count')).to_have_text('1 photo selected')
    page.keyboard.press('Shift+ArrowRight')
    page.keyboard.press('Shift+ArrowRight')
    expect(page.get_by_test_id('bulk-count')).to_have_text('3 photos selected')
    assert _focused(page) == photo_id(first, 2)
    page.keyboard.press('f')
    expect(page.get_by_text('3 photos added to Favourites')).to_be_visible()
    body = [b for m, p, b in stub.calls if p.endswith('/annotations')][-1]
    assert body['selection']['image_ids'] == [photo_id(first, i) for i in range(3)]


def test_select_all_takes_every_month(stub, page, app_url):
    lib = _open(stub, page, app_url)
    page.keyboard.press('ArrowRight')
    page.keyboard.press('Control+a')
    expect(page.get_by_test_id('bulk-count')).to_have_text(f'{lib.total:,} photos selected')


def test_a_key_acts_on_the_focused_photo_when_nothing_is_selected(stub, page, app_url):
    lib = _open(stub, page, app_url)
    page.keyboard.press('ArrowRight')
    page.keyboard.press('Delete')
    expect(page.get_by_text('1 photo moved to Trash')).to_be_visible()
    body = [b for m, p, b in stub.calls if p.endswith('/trash')][-1]
    assert body['selection']['image_ids'] == [photo_id(lib.months[0].key, 0)]
