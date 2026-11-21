"""Photos that are several files: the tile's badges, the member files in the info panel, the Live
Photo motion (plays on hover or press, muted), and "Show original" / "Show edited"."""

from __future__ import annotations

from bundles_stub import ALL, EDITED, LIVE, ORPHAN, RAW, first_photo, serve_bundles
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _tile(stub, page, app_url, i):
    v = serve_bundles(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    tile = page.locator(f'[data-image-id="{first_photo(v, i)}"]')
    expect(tile).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return tile.locator('xpath=..')


def _open(stub, page, app_url, i, viewport=DESKTOP):
    v = serve_bundles(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{first_photo(v, i)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _info(page):
    if page.viewport_size['width'] < 768:
        page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('info-panel')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_tile_says_what_the_photo_holds(stub, page, app_url):
    for i, badges in (
        (LIVE, ['live']),
        (EDITED, ['edited']),
        (RAW, ['raw']),
        (ALL, ['live', 'edited', 'raw']),
    ):
        box = _tile(stub, page, app_url, i)
        shown = box.get_by_test_id('tile-badges').locator('[data-badge]')
        expect(shown).to_have_count(len(badges))
        for badge in badges:
            expect(box.locator(f'[data-badge="{badge}"]')).to_have_attribute(
                'title', __import__('re').compile(r'\w')
            )


def test_the_info_panel_lists_every_member_file_with_its_role(stub, page, app_url):
    _open(stub, page, app_url, ALL)
    _info(page)
    rows = page.get_by_test_id('member-files').locator('li')
    expect(rows).to_have_count(3)
    expect(rows.nth(0)).to_contain_text('Live Photo motion')
    expect(rows.nth(0)).to_contain_text('IMG_0003.MOV')
    expect(rows.nth(1)).to_contain_text('Edited version')
    expect(rows.nth(2)).to_contain_text('RAW file')


def test_an_orphan_member_is_listed(stub, page, app_url):
    _open(stub, page, app_url, ORPHAN)
    _info(page)
    row = page.get_by_test_id('member-files').locator('li')
    expect(row).to_have_count(1)
    expect(row).to_contain_text('Edit recipe')
    expect(row).to_contain_text('IMG_0004.AAE')


def test_a_plain_photo_lists_no_member_files(stub, page, app_url):
    _open(stub, page, app_url, 9)
    _info(page)
    expect(page.get_by_test_id('member-files')).to_have_count(0)
