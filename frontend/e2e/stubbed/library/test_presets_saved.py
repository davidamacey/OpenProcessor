"""Presets, "Save this search", grouped filters, colours and file size (lane F9a). A preset is a
served rule the new-album editor starts from; a search with words or filters is saved as a saved
search; a grouped filter, a colour and a file-size range narrow a search and show as chips. A
field whose backend lane has not merged shows the server's own 400 sentence. Everything is
answered by the stub (`browse_stub.py`)."""

from __future__ import annotations

import json
import re

from browse_stub import COLOUR_SENTENCE, NOT_YET, PRESETS, preset, serve_browse
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import SERVER_FAILURE, hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
SEARCH = f'{LIBRARY_URL}/search'
NEW_ALBUM = f'{LIBRARY_URL}/smart-albums/new'


def _search(stub, page, app_url, query='?q=dog', viewport=DESKTOP, **serve):
    live = serve_browse(stub, **serve)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{SEARCH}{query}')
    expect(page.get_by_test_id('search-screen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return live


def _filters(page):
    return page.locator('[data-testid=browse-filters]:visible').first


# ------------------------------------------------------------------ presets


def test_the_new_album_offers_the_served_presets_and_a_preset_fills_the_rule(stub, page, app_url):
    live = serve_browse(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{NEW_ALBUM}')
    presets = page.get_by_test_id('rule-preset')
    expect(presets).to_have_count(len(PRESETS), timeout=ACTION_TIMEOUT_MS)
    expect(presets.first).to_have_text(PRESETS[0][1])
    presets.first.click()
    expect(page.get_by_test_id('smart-album-title')).to_have_value(PRESETS[0][1])
    expect(page.get_by_test_id('rule-preset-help')).to_have_text(PRESETS[0][2])
    expect(page.get_by_test_id('preview-count')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('save-smart-album').click()
    expect(page).to_have_url(re.compile(r'/smart-albums'))
    saved = [w for w in live.collections.writes if w[0] == 'POST']
    assert saved[-1][2]['rule'] == preset(*PRESETS[0])['rule']
    stub.assert_fail_closed()


def test_a_preset_keeps_a_name_the_person_already_typed(stub, page, app_url):
    serve_browse(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{NEW_ALBUM}')
    page.get_by_test_id('smart-album-title').fill('My own name')
    page.get_by_test_id('rule-preset').nth(1).click()
    expect(page.get_by_test_id('smart-album-title')).to_have_value('My own name')


def test_presets_that_do_not_load_say_so_and_the_editor_still_works(stub, page, app_url):
    serve_browse(stub)
    hold(stub, r'/library/rules/presets$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{NEW_ALBUM}')
    expect(page.get_by_test_id('rule-presets-failed')).to_contain_text(
        SERVER_FAILURE['detail'], timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('rule-condition').first).to_be_visible()


def test_an_existing_album_offers_no_presets(stub, page, app_url):
    serve_browse(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/smart-albums/s-summer')
    page.get_by_test_id('edit-rule').click()
    expect(page.get_by_test_id('smart-album-editor')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('rule-presets')).to_have_count(0)


# ------------------------------------------------------------------ save this search


def test_save_this_search_is_off_until_there_is_something_to_save(stub, page, app_url):
    _search(stub, page, app_url, query='')
    button = page.get_by_test_id('save-search')
    expect(button).to_be_disabled()
    expect(button).to_have_attribute('title', 'Search for something first')


def test_a_search_is_saved_with_its_words_and_filters_and_can_be_undone(stub, page, app_url):
    live = _search(stub, page, app_url, query='?q=dog&place=country%3APT')
    page.get_by_test_id('save-search').click()
    dialog = page.get_by_test_id('save-search-dialog')
    expect(dialog).to_be_visible()
    page.get_by_test_id('save-search-title').fill('Dogs in Portugal')
    page.get_by_test_id('save-search-confirm').click()
    expect(page.get_by_text('Saved search "Dogs in Portugal" saved')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    body = live.saved[-1]
    assert body['title'] == 'Dogs in Portugal'
    assert body['q'] == 'dog'
    assert body['filter']['place'] == ['country:PT']
    assert body['example_image_id'] is None
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Saved search removed')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert ('DELETE', 'saved-1', None) in live.collections.writes
    stub.assert_fail_closed()


def test_a_refused_save_shows_the_servers_sentence_and_keeps_the_dialog(stub, page, app_url):
    live = _search(stub, page, app_url)
    live.refuse_save = 'A saved search needs a name that is not used yet.'
    page.get_by_test_id('save-search').click()
    page.get_by_test_id('save-search-title').fill('Dogs')
    page.get_by_test_id('save-search-confirm').click()
    expect(page.get_by_test_id('save-search-error')).to_have_text(live.refuse_save)
    expect(page.get_by_test_id('save-search-dialog')).to_be_visible()


def test_the_save_dialog_takes_focus_closes_on_escape_and_returns_it(stub, page, app_url):
    _search(stub, page, app_url)
    opener = page.get_by_test_id('save-search')
    opener.focus()
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('save-search-title')).to_be_focused()
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('save-search-dialog')).to_have_count(0)
    expect(opener).to_be_focused()


# ------------------------------------------------------------------ colours


def test_colour_chips_are_the_served_colours_and_one_press_filters(stub, page, app_url):
    live = _search(stub, page, app_url, compiled=('colour',))
    chips = _filters(page).get_by_test_id('colour-chip')
    expect(chips).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    expect(chips.nth(0)).to_have_text('Red')
    expect(chips.nth(0)).to_have_attribute('aria-pressed', 'false')
    expect(_filters(page).get_by_test_id('colour-sentence')).to_have_text(COLOUR_SENTENCE)
    chips.nth(0).click()
    expect(page).to_have_url(re.compile(r'colour=red'))
    expect(page.get_by_test_id('filter-chip')).to_have_text('Colour: Red')
    expect(chips.nth(0)).to_have_attribute('aria-pressed', 'true')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert any(q.get('colour') == ['red'] for q in live.timeline_reads)
    chips.nth(0).click()
    expect(page).not_to_have_url(re.compile(r'colour='))
    stub.assert_fail_closed()


def test_a_colour_the_server_cannot_filter_by_yet_says_so_in_its_words(stub, page, app_url):
    _search(stub, page, app_url, query='?q=dog&colour=red')
    expect(page.get_by_text(NOT_YET.format(family='colour')).first).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    # The colours themselves are still there to change.
    expect(_filters(page).get_by_test_id('colour-chip')).to_have_count(4)


def test_colours_that_do_not_load_say_so(stub, page, app_url):
    serve_browse(stub)
    hold(stub, r'/library/colours$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SEARCH}?q=dog')
    expect(_filters(page).get_by_test_id('colours-failed')).to_contain_text(
        SERVER_FAILURE['detail'], timeout=ACTION_TIMEOUT_MS
    )


# ------------------------------------------------------------------ file size


def test_a_file_size_range_filters_and_shows_as_a_chip(stub, page, app_url):
    live = _search(stub, page, app_url, compiled=('size_min_bytes', 'size_max_bytes'))
    filters = _filters(page)
    filters.get_by_test_id('size-min').fill('1')
    filters.get_by_test_id('size-min').press('Enter')
    expect(page).to_have_url(re.compile(r'size_min=1048576'))
    expect(page.get_by_test_id('filter-chip')).to_have_text('File size: at least 1.0 MB')
    filters.get_by_test_id('size-max').fill('5')
    filters.get_by_test_id('size-max').press('Enter')
    expect(page).to_have_url(re.compile(r'size_max=5242880'))
    expect(page.get_by_test_id('filter-chip')).to_have_text('File size: 1.0 MB to 5.0 MB')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert any(q.get('size_min_bytes') == ['1048576'] for q in live.timeline_reads)
    stub.assert_fail_closed()


def test_a_size_that_is_not_a_number_is_not_sent(stub, page, app_url):
    _search(stub, page, app_url, compiled=('size_min_bytes',))
    box = _filters(page).get_by_test_id('size-min')
    box.fill('-3')
    box.press('Enter')
    expect(page).not_to_have_url(re.compile(r'size_min='))
    expect(_filters(page).get_by_test_id('size-error')).to_be_visible()


def test_a_size_the_server_cannot_filter_by_yet_says_so(stub, page, app_url):
    _search(stub, page, app_url, query='?q=dog&size_min=1048576')
    expect(page.get_by_text(NOT_YET.format(family='size')).first).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )


# ------------------------------------------------------------------ grouped filters


def test_a_grouped_filter_is_built_with_the_rule_builder_and_narrows_the_search(
    stub, page, app_url
):
    live = _search(stub, page, app_url, compiled=('rule',))
    _filters(page).get_by_test_id('grouped-filter').click()
    dialog = page.get_by_test_id('grouped-filter-dialog')
    expect(dialog.get_by_test_id('rule-condition').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('grouped-filter-apply').click()
    expect(dialog).to_have_count(0)
    expect(page).to_have_url(re.compile(r'rule='))
    expect(page.get_by_test_id('filter-chip')).to_have_text('Grouped filter')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    sent = [q['rule'][0] for q in live.timeline_reads if q.get('rule')]
    assert json.loads(sent[-1])['match'] == 'all'
    page.get_by_test_id('filter-chip-remove').click()
    expect(page).not_to_have_url(re.compile(r'rule='))
    stub.assert_fail_closed()


def test_a_grouped_filter_the_server_cannot_apply_yet_says_so(stub, page, app_url):
    rule = json.dumps(
        {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
    )
    _search(stub, page, app_url, query=f'?q=dog&rule={rule}')
    expect(page.get_by_text(NOT_YET.format(family='rule_groups')).first).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('filter-chip')).to_have_text('Grouped filter')


def test_an_open_grouped_filter_is_edited_and_can_be_taken_out(stub, page, app_url):
    rule = json.dumps(
        {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
    )
    _search(stub, page, app_url, query=f'?q=dog&rule={rule}', compiled=('rule',))
    _filters(page).get_by_test_id('grouped-filter').click()
    dialog = page.get_by_test_id('grouped-filter-dialog')
    expect(dialog.get_by_test_id('rule-condition')).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('grouped-filter-remove').click()
    expect(page).not_to_have_url(re.compile(r'rule='))


# ------------------------------------------------------------------ at 430


def test_at_430_the_browse_filters_are_in_the_filters_drawer(stub, page, app_url):
    _search(stub, page, app_url, viewport=NARROW, compiled=('colour',))
    expect(page.locator('[data-testid=browse-filters]:visible')).to_have_count(0)
    page.get_by_test_id('open-facets').click()
    drawer = _filters(page)
    expect(drawer.get_by_test_id('colour-chip').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    for chip in drawer.get_by_test_id('colour-chip').all():
        assert chip.bounding_box()['height'] >= 44
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
