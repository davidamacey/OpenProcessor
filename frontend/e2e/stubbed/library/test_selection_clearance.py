"""Below md a selection bar is fixed to the bottom of the screen, so the scroll area under it is
padded by the bar's measured height: the end of the list (the last tile) can be
scrolled clear of it (UX rule 7.1, 7.4). The faces bar is two rows at 430 px."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import scroll_to_end
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import serve_search


NARROW = {'width': 430, 'height': 900}

SCROLL_TO_END = """() => {
  for (const el of document.querySelectorAll('*')) {
    const s = getComputedStyle(el);
    if (/(auto|scroll)/.test(s.overflowY) && el.scrollHeight > el.clientHeight)
      el.scrollTop = el.scrollHeight;
  }
  window.scrollTo(0, document.documentElement.scrollHeight);
}"""


def _bottom(locator):
    box = locator.bounding_box()
    return box['y'] + box['height']


def _end_clears_bar(page, bar, last):
    page.evaluate(SCROLL_TO_END)
    page.wait_for_timeout(200)
    page.evaluate(SCROLL_TO_END)
    bar_top = bar.bounding_box()['y']
    assert _bottom(last) <= bar_top + 0.5, (_bottom(last), bar_top)


def test_search_results_end_above_the_selection_bar(stub, page, app_url):
    serve_library(stub)
    serve_search(stub, total=250, page_size=100)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('photo-check').first.click()
    bar = page.get_by_test_id('library-bulk-bar')
    expect(bar).to_be_visible()
    # The next pages are read as the end nears; the last tile of the last page is what must clear.
    scroll_to_end(page, 'search-more')
    _end_clears_bar(page, bar, page.get_by_test_id('photo-tile').last)


def test_the_people_grid_ends_above_the_selection_bar(stub, page, app_url):
    serve_people(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}/people')
    expect(page.get_by_test_id('person-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('person-check').first.click()
    bar = page.get_by_test_id('people-bulk')
    expect(bar).to_be_visible()
    _end_clears_bar(page, bar, page.get_by_test_id('person-tile').last)


def test_the_faces_grid_ends_above_a_two_row_selection_bar(stub, page, app_url):
    data = serve_people(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}/people/{data.person("Ana").id}?tab=faces')
    expect(page.get_by_test_id('face-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('face-tile').first.get_by_role('button').click()
    bar = page.get_by_test_id('faces-bar')
    expect(bar).to_be_visible()
    # two rows of 44 px buttons once the main acts say their words; the grid still ends above it
    assert bar.bounding_box()['height'] <= 120, bar.bounding_box()
    _end_clears_bar(page, bar, page.get_by_test_id('face-tile').last)
