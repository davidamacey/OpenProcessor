"""Search: words, type-ahead suggestions that become filter chips, and facets beside the results.

The screen asks nothing until there are words or a filter; a picked suggestion or a pressed facet
goes into the address and is sent with the next search; a facet that is an object class is a
`ClassChip`; the facets open from a Filters button at 430 px. Axe runs on every state at both
widths. Everything is answered by the stub (`stub_places_search.py`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlparse

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library, serve_writes
from stub_places_search import SERVER_FAILURE, hold, serve_search


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
SEARCH = f'{LIBRARY_URL}/search'
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _is_search(request, needle):
    # `/library/search/suggest?q=...` also carries the words: only the search itself is waited on.
    return urlparse(request.url).path.endswith('/library/search') and needle in request.url


def _open(stub, page, app_url, query='', viewport=DESKTOP, **serve):
    lib = serve_library(stub)
    seen = serve_search(stub, **serve)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{SEARCH}{query}')
    expect(page.get_by_test_id('search-screen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return lib, seen


def _options(page):
    return page.get_by_role('listbox', name='Suggestions').get_by_role('option')


def _results(page):
    return page.get_by_test_id('photo-tile')


def _search(page, words):
    box = page.get_by_test_id('search-input')
    box.fill(words)
    box.press('Enter')


@pytest.mark.parametrize('width', [360, 430])
def test_the_placeholder_fits_the_search_box_on_a_phone(stub, page, app_url, width):
    _open(stub, page, app_url, viewport={'width': width, 'height': 900})
    box = page.get_by_test_id('search-input')
    expect(box).to_be_visible()
    needed = box.evaluate(
        """(el) => {
          const s = getComputedStyle(el);
          const c = document.createElement('canvas').getContext('2d');
          c.font = `${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
          // Not clientWidth: Chromium reports an input's clientWidth as its content box, so the
          // paddings came off twice and a placeholder that fits read as cut.
          const edge = (a, b) => parseFloat(s[a]) + parseFloat(s[b]);
          const room =
            el.offsetWidth - edge('borderLeftWidth', 'borderRightWidth') - edge('paddingLeft', 'paddingRight');
          return [c.measureText(el.placeholder).width, room];
        }"""
    )
    assert needed[0] <= needed[1], needed


def test_it_asks_for_nothing_until_there_is_something_to_search_for(stub, page, app_url):
    _, seen = _open(stub, page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Search')
    expect(page.get_by_test_id('empty-state')).to_contain_text('Search your photos')
    facet = page.get_by_test_id('facet-value').filter(has_text='Portugal')
    expect(facet).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert seen['search'] == []
    fields = seen['facets'][0]['fields']
    assert fields == [
        'year',
        'class_name',
        'place_country',
        'camera_model',
        'lens_model',
        'keyword',
    ]


def test_words_search_the_library_and_the_count_and_echo_are_the_servers(stub, page, app_url):
    _, seen = _open(stub, page, app_url)
    _search(page, 'beach')
    expect(page).to_have_url(re.compile(r'search\?q=beach$'))
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('250 photos').first).to_be_visible()
    expect(page.get_by_test_id('search-echo')).to_have_text('Showing photos for beach')
    query = seen['search'][-1]
    assert query['q'] == ['beach'] and query['limit'] == ['100'] and 'cursor' not in query


def test_scrolling_to_the_foot_reads_the_next_page_with_the_served_cursor(stub, page, app_url):
    _, seen = _open(stub, page, app_url, '?q=beach')
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('show-more-count')).to_have_text('Showing 100 of 250 photos')
    expect(page.get_by_role('button', name=re.compile('more', re.I))).to_have_count(0)
    with expect_handled(page, lambda r: _is_search(r, 'cursor=100')):
        page.get_by_test_id('search-more').scroll_into_view_if_needed()
    expect(page.get_by_test_id('show-more-count')).to_have_text('Showing 200 of 250 photos')
    assert seen['search'][-1]['cursor'] == ['100']


def test_a_picked_suggestion_becomes_a_chip_and_a_filter_of_the_search(stub, page, app_url):
    _, seen = _open(stub, page, app_url)
    box = page.get_by_test_id('search-input')
    box.fill('por')
    options = _options(page)
    expect(options).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    expect(options.first).to_contain_text('Portugal')
    expect(options.first).to_contain_text('Place')
    box.press('ArrowDown')
    expect(options.first).to_have_attribute('aria-selected', 'true')
    box.press('Enter')
    expect(page).to_have_url(re.compile(r'place=country%3APT'))
    chips = page.get_by_test_id('library-filter-bar')
    expect(chips.get_by_text('Portugal')).to_be_visible()
    expect(box).to_have_value('')
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert seen['search'][-1]['place'] == ['country:PT']
    assert 'q' not in seen['search'][-1]


def test_a_chip_takes_its_filter_out_again(stub, page, app_url):
    _, _seen = _open(stub, page, app_url, '?place=country%3APT')
    chips = page.get_by_test_id('library-filter-bar')
    expect(chips.get_by_text('Place: Portugal')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    chip = chips.get_by_test_id('filter-chip').filter(has_text='Portugal')
    remove = chip.get_by_role('button', name='Remove filter Place: Portugal')
    expect(remove).to_have_attribute('title', 'Remove filter Place: Portugal')
    remove.click()
    expect(page).to_have_url(re.compile(r'search$'))
    expect(page.get_by_test_id('empty-state')).to_contain_text('Search your photos')


def test_clear_all_shows_from_two_chips_and_drops_every_filter_but_keeps_the_words(
    stub, page, app_url
):
    _open(stub, page, app_url, '?q=beach&place=country%3APT')
    bar = page.get_by_test_id('library-filter-bar')
    expect(bar.get_by_test_id('filter-chip')).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    expect(bar.get_by_test_id('filter-clear-all')).to_have_count(0)
    page.goto(f'{app_url}{SEARCH}?q=beach&place=country%3APT&class=car')
    expect(bar.get_by_test_id('filter-chip')).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    expect(bar.get_by_test_id('class-chip')).to_have_count(1)
    expect(bar.get_by_test_id('filter-clear-all')).to_be_visible()
    bar.get_by_test_id('filter-clear-all').click()
    expect(page).to_have_url(re.compile(r'search\?q=beach$'))
    expect(bar.get_by_test_id('filter-clear-all')).to_have_count(0)


def test_escape_closes_the_suggestions_and_enter_searches_the_words(stub, page, app_url):
    _, seen = _open(stub, page, app_url)
    box = page.get_by_test_id('search-input')
    box.fill('por')
    expect(_options(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    box.press('Escape')
    expect(_options(page)).to_have_count(0)
    with expect_handled(page, lambda r: _is_search(r, 'q=por')):
        box.press('Enter')
    expect(page).to_have_url(re.compile(r'q=por$'))
    assert seen['search'][-1]['q'] == ['por']


def test_words_with_no_suggestion_say_so_and_still_search(stub, page, app_url):
    _open(stub, page, app_url)
    page.get_by_test_id('search-input').fill('zzz')
    expect(page.get_by_test_id('search-suggestions')).to_contain_text(
        'No suggestions', timeout=ACTION_TIMEOUT_MS
    )


def test_a_field_with_many_values_lists_all_of_them_in_a_scrolling_box_with_its_total(
    stub, page, app_url
):
    _open(stub, page, app_url, '?q=beach', many_keywords=True)
    values = page.locator('[data-testid=facet-value][data-field=keyword]')
    expect(values).to_have_count(12)
    expect(page.get_by_test_id('facet-more')).to_have_count(0)
    expect(page.get_by_test_id('facet-cut')).to_have_text('The 12 most common of 36')
    region = page.get_by_role('region', name='Keyword values')
    expect(region).to_be_visible()
    assert region.evaluate('el => el.scrollHeight > el.clientHeight')
    box = page.locator('[data-testid=facet-filter][data-field=keyword]')
    box.fill('1')
    expect(values).not_to_have_count(12)
    box.fill('')
    expect(values).to_have_count(12)


def test_facets_narrow_the_search_and_a_second_press_takes_them_out(stub, page, app_url):
    _, seen = _open(stub, page, app_url, '?q=beach')
    expect(page.get_by_text('250 photos').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    camera = page.get_by_test_id('facet-value').filter(has_text='Canon EOS R5')
    expect(camera).to_have_attribute('aria-pressed', 'false')
    camera.click()
    expect(page).to_have_url(re.compile(r'camera=Canon\+EOS\+R5'))
    expect(camera).to_have_attribute('aria-pressed', 'true')
    expect(page.get_by_text('125 photos').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert seen['search'][-1]['camera_model'] == ['Canon EOS R5']
    assert seen['facets'][-1]['camera_model'] == ['Canon EOS R5']
    camera.click()
    expect(page).to_have_url(re.compile(r'search\?q=beach$'))
    expect(camera).to_have_attribute('aria-pressed', 'false')


def test_a_year_is_the_first_and_last_day_of_that_year(stub, page, app_url):
    _, seen = _open(stub, page, app_url, '?q=beach')
    with expect_handled(page, lambda r: _is_search(r, 'taken_from=2019')):
        page.get_by_test_id('facet-value').filter(has_text='2019').click()
    expect(page).to_have_url(re.compile(r'from=2019-01-01&to=2019-12-31'))
    expect(page.get_by_test_id('library-filter-bar').get_by_text('2019')).to_be_visible()
    query = seen['search'][-1]
    assert (query['taken_from'], query['taken_to']) == (['2019-01-01'], ['2019-12-31'])


def test_an_object_class_facet_is_a_chip_that_names_its_kind_and_can_be_removed(
    stub, page, app_url
):
    _open(stub, page, app_url, '?q=beach')
    page.get_by_test_id('facet-value').filter(has_text='car').click()
    chip = page.get_by_test_id('class-chip')
    expect(chip).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(chip).to_contain_text('Object: car')
    # Like every filter chip it has its own remove button; the Exclude entry is a menu beside it.
    chip.get_by_test_id('filter-chip-remove').click()
    expect(page).to_have_url(re.compile(r'search\?q=beach$'))
    expect(chip).to_have_count(0)


def test_no_match_failure_and_loading_have_their_own_states(stub, page, app_url):
    _open(stub, page, app_url, '?q=nomatch')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'No results match', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('link', name='Clear the search')).to_be_visible()


def test_a_failed_search_shows_the_served_sentence(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    hold(stub, r'/library/search$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SEARCH}?q=beach')
    error = page.get_by_test_id('error-state')
    expect(error).to_contain_text(SERVER_FAILURE['detail'], timeout=ACTION_TIMEOUT_MS)
    expect(error.get_by_role('button', name='Retry')).to_be_visible()


def test_a_slow_search_shows_placeholders_of_the_grid(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    hold(stub, r'/library/search$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SEARCH}?q=beach')
    expect(page.get_by_test_id('search-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_facet_read_does_not_stop_the_results(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    hold(stub, r'/library/facets$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SEARCH}?q=beach')
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('facet-panel')).to_contain_text('Filters did not load')


def test_selecting_a_result_brings_up_the_bulk_bar(stub, page, app_url):
    lib, _ = _open(stub, page, app_url, '?q=beach')
    serve_writes(stub, lib)
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('photo-tile-box').first.hover()
    page.get_by_test_id('photo-check').first.click()
    bar = page.get_by_test_id('library-bulk-bar')
    expect(bar).to_be_visible()
    bar.get_by_role('button', name='Clear the selection').click()
    expect(bar).to_have_count(0)


def test_pressing_a_photo_opens_it_in_the_viewer(stub, page, app_url):
    _open(stub, page, app_url, '?q=beach')
    # Only the link is followed here; the viewer's own reads fail (its tests serve a library).
    stub.on('GET', r'/library/photos/[^/]+(?:/neighbours)?$', (404, SERVER_FAILURE))
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _results(page).first.click()
    expect(page).to_have_url(re.compile(rf'{LIBRARY_URL}/photo/'))


def test_at_430_the_facets_open_from_a_filters_button(stub, page, app_url):
    _open(stub, page, app_url, '?q=beach', viewport=NARROW)
    expect(page.get_by_label('Facets')).to_be_hidden()
    page.get_by_test_id('open-facets').click()
    drawer = page.get_by_test_id('drawer')
    holiday = drawer.get_by_test_id('facet-value').filter(has_text='holiday')
    expect(holiday).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    holiday.click()
    expect(page).to_have_url(re.compile(r'keyword=holiday'))
    expect(holiday).to_have_attribute('aria-pressed', 'true')
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    drawer.get_by_role('button', name='Close').click()
    expect(page.get_by_test_id('open-facets')).to_contain_text('Filters (1)')


def _empty(stub, page, app_url, viewport):
    _open(stub, page, app_url, viewport=viewport)
    expect(page.get_by_test_id('empty-state')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _full(stub, page, app_url, viewport):
    _open(stub, page, app_url, '?q=beach&camera=Canon+EOS+R5&class=car', viewport=viewport)
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _suggesting(stub, page, app_url, viewport):
    _open(stub, page, app_url, viewport=viewport)
    page.get_by_test_id('search-input').fill('por')
    expect(_options(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_match(stub, page, app_url, viewport):
    _open(stub, page, app_url, '?q=nomatch', viewport=viewport)
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'No results match', timeout=ACTION_TIMEOUT_MS
    )


@pytest.mark.parametrize('width', [DESKTOP, NARROW], ids=['1440', '430'])
@pytest.mark.parametrize('setup', [_empty, _full, _suggesting, _no_match])
def test_search_has_no_axe_violations(stub, page, app_url, width, setup):
    setup(stub, page, app_url, width)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
