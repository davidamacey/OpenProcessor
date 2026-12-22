"""Albums, an album and Favourites: the album cards with Favourites first, making, editing and
deleting an album, taking photos out of one, and each screen's loading, empty and failed
state."""

from __future__ import annotations

import pytest
from collections_stub import FAVOURITES_ID, PORTUGAL_ID, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
ALBUMS = f'{LIBRARY_URL}/albums'


def _open(page, app_url, path, ready, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_albums_list_shows_favourites_first_with_served_counts(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, ALBUMS, 'collections-grid')
    expect(page.get_by_role('heading', level=1)).to_have_text('Albums')
    cards = page.locator('[data-testid=favourites-card], [data-testid=album-card]')
    expect(cards).to_have_count(len(c.albums))
    expect(cards.first).to_contain_text('Favorites')
    expect(cards.first).to_have_attribute('href', f'{ALBUMS}/favourites')
    expect(page.get_by_test_id('album-card').first).to_contain_text('Portugal 2019')
    expect(page.get_by_test_id('album-card').first).to_contain_text('120 photos')
    expect(page.get_by_test_id('album-card').first).to_have_attribute(
        'href', f'{ALBUMS}/{PORTUGAL_ID}'
    )


def test_the_sidebar_favourites_link_opens_the_served_favourites_album(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, LIBRARY_URL, 'photo-tile')
    page.get_by_test_id('sidebar-nav').get_by_role('link', name='Favorites').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Favorites')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # Favourites reads the favourite photos; it cannot be edited or deleted.
    assert c.lib.photo_requests[-1]['favourite'] == ['true']
    expect(page.get_by_test_id('edit-album')).to_have_count(0)
    expect(page.get_by_test_id('delete-album')).to_have_count(0)
    assert FAVOURITES_ID not in page.url


def test_a_new_album_is_made_and_opened(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, ALBUMS, 'collections-grid')
    page.get_by_test_id('new-album').click()
    dialog = page.get_by_role('dialog', name='New album')
    save = dialog.get_by_test_id('album-save')
    expect(save).to_be_disabled()
    dialog.get_by_test_id('album-title').fill('Winter')
    dialog.get_by_test_id('album-sort').select_option('taken_desc')
    save.click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Winter', timeout=ACTION_TIMEOUT_MS)
    (_, _, body) = wait_for_write(
        page, c.writes, lambda w: w[2] and w[2].get('sort') == 'taken_desc'
    )
    assert body == {'title': 'Winter', 'description': None, 'sort': 'taken_desc'}


def test_an_album_is_renamed_against_its_revision_and_deleted_after_asking(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, f'{ALBUMS}/{PORTUGAL_ID}', 'edit-album')
    expect(page.get_by_text('Two weeks in June')).to_be_visible()
    page.get_by_test_id('edit-album').click()
    dialog = page.get_by_role('dialog', name='Edit album')
    dialog.get_by_test_id('album-title').fill('Lisbon trip')
    dialog.get_by_test_id('album-save').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Lisbon trip')
    assert wait_for_write(
        page, c.writes, lambda w: w[2] and w[2].get('title') == 'Lisbon trip'
    ) == (
        'PATCH',
        PORTUGAL_ID,
        {
            'title': 'Lisbon trip',
            'description': 'Two weeks in June',
            'cover_image_id': None,
            'sort': 'taken_desc',
            'expected_revision': 1,
        },
    )
    page.get_by_test_id('delete-album').click()
    confirm = page.get_by_role('dialog', name='Delete this album?')
    expect(confirm).to_contain_text('stay in the library')
    page.keyboard.press('Escape')
    expect(confirm).to_have_count(0)
    wait_for_write(page, c.writes, lambda w: w[0] == 'PATCH')
    page.get_by_test_id('delete-album').click()
    confirm.get_by_role('button', name='Delete album').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Albums', timeout=ACTION_TIMEOUT_MS)
    wait_for_write(page, c.writes, lambda w: w == ('DELETE', PORTUGAL_ID, None))


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
def test_an_album_in_the_order_i_set_is_arranged_photo_by_photo(stub, page, app_url, viewport):
    c = serve_collections(stub)
    c.albums[1]['sort'] = 'position'
    ids = [p['image_id'] for p in c.ordered]
    _open(page, app_url, f'{ALBUMS}/{PORTUGAL_ID}', 'arrange-album', viewport)
    page.get_by_test_id('arrange-album').click()
    tiles = page.get_by_test_id('arrange-tile')
    expect(tiles.first).to_have_attribute('data-image-id', ids[0], timeout=ACTION_TIMEOUT_MS)
    _no_sideways_scroll(page)
    # Each tile's two buttons lie inside it: a narrow tile would cut one off.
    for tile in tiles.all():
        box = tile.bounding_box()
        for name in ('Move earlier', 'Move later'):
            button = tile.get_by_role('button', name=name).bounding_box()
            assert box['x'] <= button['x']
            assert button['x'] + button['width'] <= box['x'] + box['width']
    tiles.first.get_by_role('button', name='Move later').click()
    expect(tiles.first).to_have_attribute('data-image-id', ids[1])
    expect(tiles.nth(1)).to_have_attribute('data-image-id', ids[0])
    assert wait_for_write(page, c.writes, lambda w: w[0] == 'REORDER') == (
        'REORDER',
        PORTUGAL_ID,
        {'image_ids': [ids[0]], 'after_image_id': ids[1], 'expected_revision': 1},
    )
    page.get_by_test_id('arrange-done').click()
    expect(page.get_by_test_id('arrange-album')).to_be_visible()
    # Moving the tile whose button has the focus once threw in the list's focusout handler.
    assert not [c for c in stub.console_errors if c.startswith('pageerror')]


@pytest.mark.parametrize('sort', ['position', 'taken_asc'])
def test_an_album_page_shows_its_photos_in_the_albums_order(stub, page, app_url, sort):
    c = serve_collections(stub)
    c.albums[1]['sort'] = sort
    c.ordered = c.ordered[::-1]
    ids = [p['image_id'] for p in c.ordered]
    _open(page, app_url, f'{ALBUMS}/{PORTUGAL_ID}', 'photo-tile')
    tiles = page.get_by_test_id('photo-tile')
    expect(tiles).to_have_count(len(ids))
    shown = [t.get_attribute('data-image-id') for t in tiles.all()]
    assert shown == ids
    _no_sideways_scroll(page)
    page.get_by_test_id('photo-check').first.click()
    page.get_by_test_id('remove-from-album').click()
    wait_for_write(page, c.writes, lambda w: w[:2] == ('REMOVE', PORTUGAL_ID))


def test_a_stale_edit_shows_the_served_refusal(stub, page, app_url):
    serve_collections(stub)
    stub.on(
        'PATCH',
        r'/library/albums/[^/]+$',
        (409, {'detail': 'This album changed while you were editing it. Reload and try again.'}),
    )
    _open(page, app_url, f'{ALBUMS}/{PORTUGAL_ID}', 'edit-album')
    page.get_by_test_id('edit-album').click()
    dialog = page.get_by_role('dialog', name='Edit album')
    dialog.get_by_test_id('album-title').fill('Other')
    dialog.get_by_test_id('album-save').click()
    expect(dialog.get_by_test_id('album-error')).to_contain_text('changed while you were editing')
    expect(dialog).to_be_visible()


def test_photos_selected_in_an_album_can_be_removed_with_undo(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, f'{ALBUMS}/{PORTUGAL_ID}', 'photo-tile')
    assert c.lib.photo_requests[-1]['album'] == [PORTUGAL_ID]
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('remove-from-album').click()
    expect(page.get_by_text('removed from the album')).to_be_visible()
    (method, path, body) = wait_for_write(page, c.writes, lambda w: w[0] == 'REMOVE')
    assert (method, path) == ('REMOVE', PORTUGAL_ID)
    assert body['selection']['buckets']
    expect(page.get_by_role('button', name='Undo')).to_be_visible()


def test_an_empty_album_and_an_empty_list_say_what_to_do(stub, page, app_url):
    serve_collections(stub, total=0)
    _open(page, app_url, f'{ALBUMS}/a-empty', 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('This album is empty')
    c = serve_collections(stub, total=0)
    c.albums.clear()
    page.goto(f'{app_url}{ALBUMS}')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No albums yet')
    # One primary act in the view: the empty state's, not the header's too.
    expect(page.get_by_test_id('new-album')).to_have_count(0)
    expect(
        page.get_by_test_id('empty-state').get_by_role('button', name='New album')
    ).to_be_visible()


def test_a_failed_read_shows_the_served_sentence_and_retries(stub, page, app_url):
    serve_collections(stub)
    stub.on('GET', r'/library/albums$', (500, {'detail': 'The albums could not be read.'}))
    _open(page, app_url, ALBUMS, 'error-state')
    expect(page.get_by_test_id('error-state-message')).to_contain_text('could not be read')
    serve_collections(stub)
    page.get_by_test_id('error-state').get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('collections-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_favourites_says_favourites_not_album(stub, page, app_url):
    serve_collections(stub)
    stub.on(
        'GET', r'/library/timeline/buckets$', (500, {'detail': 'The photos could not be read.'})
    )
    _open(page, app_url, f'{ALBUMS}/favourites', 'error-state')
    expect(page.get_by_test_id('error-state')).to_contain_text('Your favorites did not load')
    stub.on('GET', r'/library/albums$', (500, {'detail': 'The albums could not be read.'}))
    page.goto(f'{app_url}{ALBUMS}/favourites')
    expect(page.get_by_test_id('error-state')).to_contain_text(
        'Your favorites did not load', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('heading', level=1)).to_have_text('Favorites')
    page.goto(f'{app_url}{ALBUMS}/{PORTUGAL_ID}')
    stub.on('GET', rf'/library/albums/{PORTUGAL_ID}$', (500, {'detail': 'no'}))
    page.reload()
    expect(page.get_by_test_id('error-state')).to_contain_text('This album did not load')


def test_the_screens_fit_430_px(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url, ALBUMS, 'collections-grid', NARROW)
    _no_sideways_scroll(page)
    page.goto(f'{app_url}{ALBUMS}/{PORTUGAL_ID}')
    expect(page.get_by_test_id('edit-album')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _no_sideways_scroll(page)


def test_a_list_with_only_favourites_offers_new_album_and_says_it_is_the_only_album(
    stub, page, app_url
):
    c = serve_collections(stub)
    c.albums[:] = [a for a in c.albums if a['kind'] == 'favourites']
    _open(page, app_url, ALBUMS, 'collections-grid')
    expect(page.get_by_test_id('favourites-card')).to_be_visible()
    # No card says "you have none" above a card: a line says Favourites is the only album so far.
    expect(page.get_by_test_id('empty-state')).to_have_count(0)
    expect(page.get_by_test_id('albums-only-favourites')).to_contain_text(
        'Favorites is your only album so far'
    )
    expect(page.get_by_test_id('new-album')).to_be_visible()
