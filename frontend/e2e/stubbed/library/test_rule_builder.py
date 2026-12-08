"""Smart albums and the rule builder: the cards with live counts, making a rule on the served
schema (tests, nested groups, the served limits), the live preview of the unsaved rule, saving,
editing and deleting after asking, and the served refusal of a rule."""

from __future__ import annotations

import re

from collections_stub import serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import serve_search


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
LIST = f'{LIBRARY_URL}/smart-albums'
NEW = f'{LIST}/new'


def _open(page, app_url, path, ready, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _editor(page, app_url, viewport=DESKTOP):
    _open(page, app_url, NEW, 'smart-album-editor', viewport)
    expect(page.get_by_test_id('rule-condition').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return page.get_by_test_id('smart-album-editor')


def test_the_new_smart_album_explains_its_kind_and_pinning(stub, page, app_url):
    serve_collections(stub)
    editor = _editor(page, app_url)
    expect(editor.get_by_test_id('smart-album-kind-help')).to_contain_text('smart album')
    expect(editor.get_by_test_id('smart-album-pinned-help')).to_have_text(
        'A pinned album comes first in the list.'
    )


def test_the_list_shows_live_counts_and_a_capped_count(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url, LIST, 'collections-grid')
    expect(page.get_by_role('heading', level=1)).to_have_text('Smart albums')
    cards = page.get_by_test_id('smart-album-card')
    expect(cards).to_have_count(2)
    expect(cards.nth(0)).to_contain_text('52 photos')
    expect(cards.nth(1)).to_contain_text('10,000+ photos')
    expect(cards.nth(1)).to_contain_text('Saved search')


def test_a_new_rule_starts_with_one_test_and_previews_what_it_matches(stub, page, app_url):
    c = serve_collections(stub)
    editor = _editor(page, app_url)
    expect(editor.get_by_test_id('rule-condition')).to_have_count(1)
    expect(editor.get_by_test_id('preview-count')).to_have_text(
        'Matches 52 photos', timeout=ACTION_TIMEOUT_MS
    )
    expect(editor.get_by_test_id('preview-photos').get_by_role('img')).to_have_count(6)
    assert c.previews[-1] == {
        'rule': {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
    }


def test_a_test_with_nothing_filled_in_holds_back_the_preview_and_save(stub, page, app_url):
    c = serve_collections(stub)
    editor = _editor(page, app_url)
    expect(editor.get_by_test_id('preview-count')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    editor.get_by_test_id('add-test').first.click()
    second = editor.get_by_test_id('rule-condition').nth(1)
    second.get_by_label('Test 2: what to test').select_option('class_name')
    expect(editor.get_by_test_id('preview-incomplete')).to_be_visible()
    editor.get_by_test_id('smart-album-title').fill('Cars')
    expect(editor.get_by_test_id('save-smart-album')).to_be_disabled()
    n_previews = len(c.previews)
    # Words are typed, or picked from the served choices, and make the rule complete.
    second.get_by_label('Test 2: add a value').fill('car')
    second.get_by_label('Test 2: add a value').press('Enter')
    expect(second.get_by_text('car', exact=True)).to_be_visible()
    expect(editor.get_by_test_id('save-smart-album')).to_be_enabled()
    expect(editor.get_by_test_id('preview-count')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert len(c.previews) > n_previews
    assert c.previews[-1]['rule']['rules'][1] == {
        'field': 'class_name',
        'op': 'contains_any',
        'value': ['car'],
    }
    options = second.locator('datalist option')
    expect(options).to_have_count(3)


def test_changing_the_field_resets_the_operator_and_the_value(stub, page, app_url):
    serve_collections(stub)
    editor = _editor(page, app_url)
    row = editor.get_by_test_id('rule-condition').first
    row.get_by_label('Test 1: what to test').select_option('taken_at')
    expect(row.get_by_label('Test 1: from')).to_have_value('')
    expect(row.get_by_label('Test 1: how to test it')).to_have_value('between')
    row.get_by_label('Test 1: from').fill('2019-06-01')
    row.get_by_label('Test 1: to').fill('2019-08-31')
    expect(editor.get_by_test_id('preview-count')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    row.get_by_label('Test 1: what to test').select_option('text')
    expect(row.get_by_label('Test 1: value')).to_have_value('')
    expect(row.get_by_label('Test 1: how to test it')).to_have_value('contains')


def test_groups_nest_to_the_served_depth_and_the_served_test_limit_stops_adding(
    stub, page, app_url
):
    c = serve_collections(stub)
    c.max_conditions = 4
    editor = _editor(page, app_url)
    editor.get_by_test_id('add-group').first.click()
    groups = editor.get_by_test_id('rule-group')
    expect(groups).to_have_count(2)
    nested = groups.nth(1)
    nested.get_by_label('Group 2: how the tests combine').select_option('none')
    nested.get_by_test_id('add-group').click()
    expect(editor.get_by_test_id('rule-group')).to_have_count(3)
    # Three levels is the served depth: the innermost group cannot hold another group.
    innermost = editor.get_by_test_id('rule-group').nth(2)
    expect(innermost.get_by_test_id('add-group')).to_be_disabled()
    # Three tests in; one more fits, then the served limit of four.
    editor.get_by_test_id('add-test').first.click()
    expect(editor.get_by_test_id('rule-condition')).to_have_count(4)
    expect(editor.get_by_test_id('add-test').first).to_be_disabled()
    expect(editor.get_by_test_id('add-test').first).to_have_attribute(
        'title', 'A rule holds at most 4 tests'
    )
    # Taking a test out gives room back; the last test of the rule cannot be removed.
    editor.get_by_role('button', name='Remove Test 2.1').click()
    expect(editor.get_by_test_id('add-test').first).to_be_enabled()


def test_saving_a_new_smart_album_sends_the_rule_and_opens_it(stub, page, app_url):
    c = serve_collections(stub)
    serve_search(stub)  # a saved search opens on the search screen
    editor = _editor(page, app_url)
    editor.get_by_test_id('smart-album-title').fill('Favorites of 2019')
    editor.get_by_text('Saved search').click()
    editor.get_by_test_id('smart-album-pinned').click()
    expect(editor.get_by_test_id('smart-album-pinned')).to_have_attribute('aria-pressed', 'true')
    editor.get_by_test_id('save-smart-album').click()
    # A saved search opens in Search, under its own bar (`SmartAlbumPage` hands it over).
    expect(page.get_by_test_id('saved-search-title')).to_have_text(
        'Favorites of 2019', timeout=ACTION_TIMEOUT_MS
    )
    expect(page).to_have_url(re.compile(r'/library/search\?saved_search='))
    (method, _, body) = wait_for_write(page, c.writes, lambda w: w[0] == 'POST')
    assert method == 'POST'
    assert body['title'] == 'Favorites of 2019'
    assert body['kind'] == 'saved_search'
    assert body['pinned'] is True
    assert body['rule']['rules'] == [{'field': 'favourite', 'op': 'is', 'value': True}]


def test_the_served_refusal_of_a_rule_is_shown_and_nothing_is_lost(stub, page, app_url):
    serve_collections(stub)
    stub.on(
        'POST',
        r'/library/smart_albums$',
        (
            422,
            {
                'detail': {
                    'error': 'rule_invalid',
                    'message': 'A rule may not test the same field twice in one group.',
                    'path': 'rules[1].field',
                }
            },
        ),
    )
    editor = _editor(page, app_url)
    editor.get_by_test_id('smart-album-title').fill('Twice')
    editor.get_by_test_id('save-smart-album').click()
    expect(editor.get_by_test_id('save-error')).to_have_text(
        'A rule may not test the same field twice in one group.'
    )
    expect(editor.get_by_test_id('smart-album-title')).to_have_value('Twice')


def test_a_smart_album_shows_its_photos_and_its_rule_is_edited_in_place(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, f'{LIST}/s-summer', 'photo-tile')
    assert c.lib.photo_requests[-1]['smart_album'] == ['s-summer']
    page.get_by_test_id('edit-rule').click()
    editor = page.get_by_test_id('smart-album-editor')
    expect(editor.get_by_test_id('rule-condition')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    expect(editor.get_by_test_id('smart-album-title')).to_have_value('Summer favorites')
    editor.get_by_test_id('smart-album-title').fill('Summer 2019')
    editor.get_by_test_id('save-smart-album').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Summer 2019')
    (method, path, body) = wait_for_write(page, c.writes, lambda w: w[0] == 'PUT')
    assert (method, path, body['title']) == ('PUT', 's-summer', 'Summer 2019')


# The summer album's rule holds two tests, so its sentence names both (`ruleSummary.ts`).
RULE_SENTENCE = 'Matches all of: Favorite is yes; Date taken is between Jun 1 – Aug 31, 2019'


def test_a_smart_album_says_what_its_rule_matches_and_links_back(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url, f'{LIST}/s-summer', 'photo-tile')
    expect(page.get_by_test_id('timeline')).to_contain_text(RULE_SENTENCE)
    page.get_by_test_id('page-back').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Smart albums')


def test_an_empty_smart_album_shows_its_rule_and_offers_edit_rule_in_its_empty_state(
    stub, page, app_url
):
    c = serve_collections(stub)
    c.smart_albums[0]['count'] = 0
    _open(page, app_url, f'{LIST}/s-summer', 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text(RULE_SENTENCE)
    # The header keeps the one filled Edit rule; the empty state offers it as a plain button.
    expect(page.get_by_test_id('edit-rule')).to_have_class(re.compile(r'btn-primary'))
    expect(page.get_by_test_id('empty-edit-rule')).not_to_have_class(re.compile(r'btn-primary'))
    expect(page.get_by_test_id('empty-edit-rule')).to_have_text('Edit rule')


def test_cancel_leaves_the_rule_unsaved(stub, page, app_url):
    c = serve_collections(stub)
    editor = _editor(page, app_url)
    editor.get_by_test_id('cancel-edit').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Smart albums')
    assert c.writes == []


def test_deleting_a_smart_album_asks_once_and_says_it_cannot_be_brought_back(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, f'{LIST}/s-summer', 'delete-smart-album')
    page.get_by_test_id('delete-smart-album').click()
    dialog = page.get_by_role('dialog', name='Delete this smart album?')
    expect(dialog).to_contain_text('cannot be brought back')
    dialog.get_by_role('button', name='Cancel').click()
    assert c.writes == []
    page.get_by_test_id('delete-smart-album').click()
    dialog.get_by_role('button', name='Delete smart album').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Smart albums')
    wait_for_write(page, c.writes, lambda w: w == ('DELETE', 's-summer', None))
    expect(page.get_by_test_id('smart-album-card')).to_have_count(1)


def test_empty_and_failed_states(stub, page, app_url):
    c = serve_collections(stub)
    c.smart_albums.clear()
    _open(page, app_url, LIST, 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No smart albums yet')
    expect(page.get_by_test_id('new-smart-album')).to_have_count(0)
    stub.on('GET', r'/library/rules/schema$', (500, {'detail': 'The rules could not be read.'}))
    page.goto(f'{app_url}{NEW}')
    expect(page.get_by_test_id('error-state-message')).to_contain_text('rules could not be read')
    serve_collections(stub)
    page.get_by_test_id('error-state').get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('rule-condition').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_builder_fits_430_px(stub, page, app_url):
    serve_collections(stub)
    editor = _editor(page, app_url, NARROW)
    editor.get_by_test_id('add-group').first.click()
    expect(editor.get_by_test_id('rule-group')).to_have_count(2)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
