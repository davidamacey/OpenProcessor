"""Single-screen states: the metadata report's loading skeleton and camera table at 430 px, the
keyword list's total and filter, the trash's help and Select all, and the search filters drawer's
footer (UX rule 5, 3.5, 7.3, 7.4)."""

from __future__ import annotations

import re

import pytest
from collections_stub import keyword, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, camera_row, metadata_report, serve_library, serve_report
from stub_places_search import hold, serve_search


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
LONG_MODEL = 'EOS R5 Mark II with the long kit lens attached'


def test_the_loading_report_shows_four_tiles_and_table_rows(stub, page, app_url):
    serve_report(stub)
    hold(stub, r'/library/metadata/report$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/metadata')
    expect(page.get_by_test_id('report-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('report-stat-skeleton')).to_have_count(4)
    expect(page.get_by_test_id('report-rows-skeleton')).to_be_visible()


def _report_at(stub, page, app_url, viewport):
    cameras = [camera_row(0, make='Canon', model=LONG_MODEL), camera_row(1), camera_row(2)]
    report = metadata_report()
    report['cameras'] = cameras
    serve_report(stub, report)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/metadata')
    page.get_by_test_id('data-table').wait_for(timeout=ACTION_TIMEOUT_MS)


def test_the_camera_table_stacks_in_a_narrow_pane_with_nothing_clipped_or_scrolling(
    stub, page, app_url
):
    _report_at(stub, page, app_url, NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    table = page.get_by_test_id('data-table')
    assert not table.evaluate('(el) => el.scrollWidth > el.clientWidth')
    expect(page.get_by_test_id('data-table-fade')).to_have_count(0)
    row = table.locator('tbody tr').first
    assert row.evaluate('el => getComputedStyle(el).display') == 'block'
    labels = row.locator('td').evaluate_all('els => els.map(e => e.dataset.label)')
    assert labels[:3] == ['Camera', 'Serial ending', 'Photos']


def test_a_long_camera_name_is_one_line_cut_by_the_cell_with_the_whole_name_as_the_tooltip(
    stub, page, app_url
):
    _report_at(stub, page, app_url, DESKTOP)
    full = f'Canon {LONG_MODEL}'
    cell = page.get_by_test_id('data-table').locator('tbody td:first-child').first
    assert cell.get_attribute('title') == full
    assert cell.inner_text() == full
    # The row is as tall as its tallest cell, so count the lines of the name itself.
    height, line = cell.locator('span').evaluate(
        '(e) => [e.getBoundingClientRect().height, parseFloat(getComputedStyle(e).lineHeight)]'
    )
    style = cell.evaluate(
        '(e) => [getComputedStyle(e).whiteSpace, getComputedStyle(e).textOverflow]'
    )
    assert height <= line + 1, (height, line)
    assert style == ['nowrap', 'ellipsis']
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def _many_keywords(stub, n):
    c = serve_collections(stub)
    c.keywords.extend(keyword(f'k-x{i}', f'Topic {i}', None, f'Topic {i}', 1 + i) for i in range(n))
    return c


def test_a_long_keyword_list_shows_its_total_and_a_filter(stub, page, app_url):
    _many_keywords(stub, 60)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/keywords')
    total = page.get_by_test_id('keywords-total')
    expect(total).to_have_text('65 keywords', timeout=ACTION_TIMEOUT_MS)
    rows = page.get_by_test_id('keyword-row')
    # Only the rows near the screen are in the page; the feed says how many there are.
    feed = page.get_by_role('feed', name='Keywords')
    expect(feed.get_by_role('article').first).to_have_attribute('aria-setsize', '65')
    page.get_by_test_id('keywords-filter').fill('topic 5')
    expect(rows).to_have_count(11)
    expect(page.get_by_role('status').filter(has_text='11 keywords shown')).to_be_visible()
    page.get_by_test_id('keywords-filter').fill('lisbon')
    expect(rows).to_have_count(3)
    page.get_by_test_id('keywords-filter').fill('zzzz')
    expect(page.get_by_test_id('keywords-no-match')).to_contain_text('No keyword matches "zzzz"')


def test_a_short_keyword_list_has_no_filter(stub, page, app_url):
    serve_collections(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/keywords')
    expect(page.get_by_test_id('keyword-row').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('keywords-filter')).to_have_count(0)
    expect(page.get_by_test_id('keywords-total')).to_have_count(0)


def test_the_trash_says_what_selecting_does_and_has_a_visible_select_all(stub, page, app_url):
    serve_collections(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/trash')
    expect(page.get_by_test_id('trash-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('trash-help')).to_contain_text('Select photos to restore them')
    page.get_by_test_id('trash-select-all').click()
    expect(page.get_by_test_id('trash-count')).to_have_text('8 photos selected')
    expect(page.get_by_test_id('restore')).to_be_visible()


def test_the_filters_drawer_at_430_has_a_footer_with_show_and_clear_all(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach&place=country%3APT')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('open-facets').click()
    footer = page.get_by_test_id('drawer').get_by_test_id('facets-footer')
    expect(footer).to_be_visible()
    done = footer.get_by_test_id('facets-done')
    expect(done).to_have_text(re.compile(r'^\s*Show [\d,]+ photos?\s*$'))
    clear = footer.get_by_test_id('facets-clear-all')
    expect(clear).to_be_enabled()
    for button in (done, clear):
        assert button.bounding_box()['height'] >= 44
    clear.click()
    expect(page).to_have_url(re.compile(r'search\?q=beach$'))
    expect(clear).to_be_disabled()
    done.click()
    expect(page.get_by_test_id('drawer')).to_have_count(0)


@pytest.mark.parametrize(
    ('path', 'ready'),
    [
        ('recent', 'timeline'),
        ('smart-albums/s-summer', 'timeline'),
        ('trash', 'trash-grid'),
    ],
)
def test_a_capped_list_total_reads_10000_plus_in_every_photo_list_header(
    stub, page, app_url, path, ready
):
    serve_collections(stub, total=20_000, n_months=40, capped=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/{path}')
    expect(page.get_by_test_id(ready)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    header = page.locator('header').filter(has=page.get_by_role('heading', level=1)).first
    expect(header).to_contain_text('10,000+ photos', timeout=ACTION_TIMEOUT_MS)
    expect(header).not_to_contain_text('or more')


def test_a_long_camera_name_wraps_whole_in_the_stacked_table_on_a_phone(stub, page, app_url):
    _report_at(stub, page, app_url, NARROW)
    full = f'Canon {LONG_MODEL}'
    cell = page.get_by_test_id('data-table').locator('tbody td:first-child').first
    assert cell.get_attribute('title') == full
    assert cell.inner_text() == full
    assert cell.evaluate('(e) => getComputedStyle(e).textOverflow') != 'ellipsis'
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
