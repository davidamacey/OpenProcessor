"""Keywords: the tree with served counts, collapsing, making a keyword (also inside another),
renaming, deleting after asking (a keyword with keywords inside is refused in the server's
words), opening the photos of a keyword, and the empty, loading and failed states."""

from __future__ import annotations

from collections_stub import keyword, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
KEYWORDS = f'{LIBRARY_URL}/keywords'


def _open(page, app_url, path=KEYWORDS, viewport=DESKTOP, ready='keyword-tree'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _row(page, name):
    return page.get_by_test_id('keyword-row').filter(
        has=page.get_by_role('link', name=name, exact=True)
    )


def _menu(page, name, item):
    _row(page, name).get_by_test_id('keyword-menu').click()
    page.get_by_role('menuitem', name=item).click()


def test_the_tree_lists_parents_before_children_with_served_counts(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Keywords')
    names = page.get_by_test_id('keyword-link')
    expect(names).to_have_text(['Animals', 'Birthday', 'Travel', 'Portugal', 'Lisbon'])
    expect(_row(page, 'Travel').get_by_test_id('keyword-count')).to_have_text('340 photos')

    def pad(name):
        return _row(page, name).evaluate('e => parseInt(getComputedStyle(e).paddingLeft)')

    assert pad('Travel') < pad('Portugal') < pad('Lisbon')


def test_each_edit_menu_is_named_by_its_keyword(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url)
    menus = page.get_by_test_id('keyword-menu')
    expect(menus.nth(0)).to_have_attribute('aria-label', 'Edit Animals')
    expect(page.get_by_role('button', name='Edit Lisbon')).to_have_count(1)


def test_a_keyword_with_keywords_inside_collapses_and_opens_again(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url)
    _row(page, 'Travel').get_by_role('button', name='Hide the keywords inside Travel').click()
    expect(page.get_by_test_id('keyword-link')).to_have_text(['Animals', 'Birthday', 'Travel'])
    _row(page, 'Travel').get_by_role('button', name='Show the keywords inside Travel').click()
    expect(page.get_by_test_id('keyword-row')).to_have_count(5)


def test_create_keyword_says_why_it_is_off_while_the_name_is_empty(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url)
    page.get_by_test_id('new-keyword').click()
    save = page.get_by_role('dialog', name='New keyword').get_by_test_id('keyword-save')
    expect(save).to_be_disabled()
    expect(save).to_have_attribute('title', 'Type a keyword first')
    page.get_by_test_id('keyword-name').fill('Food')
    expect(save).not_to_have_attribute('title', 'Type a keyword first')


def test_new_keywords_are_made_at_the_top_and_inside_another(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url)
    page.get_by_test_id('new-keyword').click()
    dialog = page.get_by_role('dialog', name='New keyword')
    expect(dialog.get_by_test_id('keyword-save')).to_be_disabled()
    dialog.get_by_test_id('keyword-name').fill('Food')
    dialog.get_by_test_id('keyword-save').click()
    expect(_row(page, 'Food')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    wait_for_write(
        page, c.writes, lambda w: w == ('POST', 'keywords', {'name': 'Food', 'parent_id': None})
    )
    _menu(page, 'Animals', 'Add a keyword inside')
    inside = page.get_by_role('dialog', name='New keyword inside Animals')
    inside.get_by_test_id('keyword-name').fill('Dogs')
    inside.get_by_test_id('keyword-save').click()
    expect(_row(page, 'Dogs')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    wait_for_write(page, c.writes, lambda w: w[2] == {'name': 'Dogs', 'parent_id': 'k-animals'})


def test_a_keyword_is_renamed(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url)
    _menu(page, 'Birthday', 'Rename')
    dialog = page.get_by_role('dialog', name='Rename keyword')
    expect(dialog.get_by_test_id('keyword-name')).to_have_value('Birthday')
    dialog.get_by_test_id('keyword-name').fill('Birthdays')
    dialog.get_by_test_id('keyword-save').click()
    expect(_row(page, 'Birthdays')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    wait_for_write(
        page,
        c.writes,
        lambda w: w == ('PATCH', 'k-birthday', {'name': 'Birthdays', 'parent_id': None}),
    )


def test_deleting_asks_first_and_a_parent_is_refused_in_the_servers_words(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url)
    _menu(page, 'Birthday', 'Delete keyword')
    dialog = page.get_by_role('dialog', name='Delete this keyword?')
    expect(dialog).to_contain_text('15 photos')
    page.keyboard.press('Escape')
    assert c.writes == []
    _menu(page, 'Birthday', 'Delete keyword')
    dialog.get_by_role('button', name='Delete keyword').click()
    expect(_row(page, 'Birthday')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    wait_for_write(page, c.writes, lambda w: w == ('DELETE', 'k-birthday', None))
    _menu(page, 'Travel', 'Delete keyword')
    dialog.get_by_role('button', name='Delete keyword').click()
    expect(page.get_by_text('This keyword has keywords inside it.')).to_be_visible()
    expect(_row(page, 'Travel')).to_be_visible()


def test_a_keyword_opens_its_photos_and_all_keywords_goes_back(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url)
    _row(page, 'Portugal').get_by_role('link', name='Portugal').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Travel/Portugal')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert c.lib.photo_requests[-1]['keyword'] == ['Travel/Portugal']
    page.get_by_test_id('page-back').click()
    expect(page.get_by_test_id('keyword-tree')).to_be_visible()


def test_empty_loading_and_failed_states(stub, page, app_url):
    c = serve_collections(stub)
    c.keywords.clear()
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No keywords yet')
    expect(page.get_by_test_id('new-keyword')).to_have_count(0)
    stub.on('GET', r'/library/keywords$', (500, {'detail': 'The keywords could not be read.'}))
    page.goto(f'{app_url}{KEYWORDS}')
    expect(page.get_by_test_id('error-state-message')).to_contain_text('could not be read')
    c.keywords.append(
        {
            'keyword_id': 'k-1',
            'name': 'One',
            'parent_id': None,
            'path': 'One',
            'count': 1,
            'source': 'user',
        }
    )
    serve_collections(stub)
    page.get_by_test_id('error-state').get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('keyword-tree')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_tree_fits_430_px(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    _row(page, 'Lisbon').get_by_test_id('keyword-menu').click()
    expect(page.get_by_role('menuitem', name='Rename')).to_be_visible()


def test_a_long_list_draws_only_the_rows_near_the_screen_and_says_how_many_there_are(
    stub, page, app_url
):
    c = serve_collections(stub)
    c.keywords[:] = [
        keyword(f'k-{i}', f'Word {i:03d}', None, f'Word {i:03d}', i) for i in range(250)
    ]
    _open(page, app_url)
    expect(page.get_by_test_id('keywords-total')).to_have_text('250 keywords')
    expect(page.get_by_test_id('keyword-row').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert 0 < page.get_by_test_id('keyword-row').count() < 100
    expect(page.get_by_role('feed', name='Keywords')).to_have_count(1)
    # Scrolling to the end brings the last keyword in; nothing is pressed to read more.
    page.get_by_test_id('library-pane').evaluate('el => { el.scrollTop = el.scrollHeight; }')
    expect(page.get_by_test_id('keyword-link').filter(has_text='Word 249')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert page.get_by_test_id('keyword-row').count() < 100


def test_a_flat_list_has_no_empty_column_before_each_keyword(stub, page, app_url):
    c = serve_collections(stub)
    c.keywords[:] = [
        keyword('k-a', 'Alpha', None, 'Alpha', 3),
        keyword('k-b', 'Beta', None, 'Beta', 2),
    ]
    _open(page, app_url)
    icon_x = page.get_by_test_id('keyword-row').first.locator('svg').first.bounding_box()['x']
    row_x = page.get_by_test_id('keyword-row').first.bounding_box()['x']
    assert icon_x - row_x < 12, (icon_x, row_x)
