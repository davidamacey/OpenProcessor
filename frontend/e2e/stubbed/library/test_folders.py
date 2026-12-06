"""Folders (lane F9a): the library's folders one level at a time with the served counts and
sentences, a folder's photos as the Photos timeline narrowed by it, and the screen's states at
1,440 and 430 px. Everything is answered by the stub (`browse_stub.py`)."""

from __future__ import annotations

import re

from browse_stub import NOT_YET, SENTENCE, TIMELINE_NOTE, serve_browse
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import scroll_to_end
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import SERVER_FAILURE, hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
FOLDERS = f'{LIBRARY_URL}/folders'


def _open(stub, page, app_url, query='', viewport=DESKTOP, **serve):
    live = serve_browse(stub, **serve)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{FOLDERS}{query}')
    return live


def _rows(page):
    return page.get_by_test_id('folder-row')


def test_the_top_level_lists_the_served_folders_with_their_counts(stub, page, app_url):
    _open(stub, page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Folders')
    expect(_rows(page)).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text(SENTENCE)).to_be_visible()
    counts = page.get_by_test_id('folder-count').all_text_contents()
    assert counts == ['312 photos', '12,040 photos', '10,000+ photos', '— photos']
    # A folder with folders inside opens them; one without has no link into it.
    expect(_rows(page).nth(1).get_by_test_id('folder-open')).to_have_attribute(
        'href', re.compile(r'/folders\?path=source%2Fnas$')
    )
    expect(_rows(page).nth(0).get_by_test_id('folder-open')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_sentence_under_the_title_claims_no_count_the_list_does_not_show(stub, page, app_url):
    # The sentence is the server's one sentence; a count in it would not match an empty or a paged list.
    _open(stub, page, app_url, tree={})
    expect(page.get_by_test_id('empty-state')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text(SENTENCE)).to_be_visible()
    assert not re.search(r'\d+ folders', page.get_by_role('main').inner_text())
    stub.assert_fail_closed()


def test_opening_a_folder_shows_what_is_inside_with_a_trail_back(stub, page, app_url):
    _open(stub, page, app_url)
    _rows(page).nth(1).get_by_test_id('folder-open').click()
    expect(page).to_have_url(re.compile(r'/folders\?path=source%2Fnas$'))
    expect(_rows(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text(TIMELINE_NOTE)).to_be_visible()
    trail = page.get_by_test_id('folders-trail')
    expect(trail.get_by_role('link', name='All folders')).to_be_visible()
    expect(trail.get_by_text('nas')).to_have_attribute('aria-current', 'page')
    trail.get_by_role('link', name='source').click()
    expect(page).to_have_url(re.compile(r'/folders\?path=source$'))
    stub.assert_fail_closed()


def test_show_photos_opens_the_timeline_narrowed_by_the_folder(stub, page, app_url):
    live = _open(stub, page, app_url, '?path=source%2Fnas', compiled=('folder',))
    expect(_rows(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    _rows(page).nth(0).get_by_test_id('folder-photos').click()
    expect(page).to_have_url(re.compile(r'/library\?folder=source%2Fnas%2FTrips$'))
    chip = page.get_by_test_id('filter-chip')
    expect(chip).to_have_text('Folder: source/nas/Trips', timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert any(q.get('folder') == ['source/nas/Trips'] for q in live.timeline_reads)
    page.get_by_test_id('filter-chip-remove').click()
    expect(page).to_have_url(re.compile(r'/library$'))
    expect(page.get_by_test_id('filter-chip')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_folder_primary_button_shows_the_photos_of_the_open_folder(stub, page, app_url):
    _open(stub, page, app_url, '?path=source%2Fnas%2FTrips')
    expect(page.get_by_test_id('folder-show-photos')).to_have_attribute(
        'href', re.compile(r'/library\?folder=source%2Fnas%2FTrips$')
    )
    # The top level has no folder to show photos of.
    page.goto(f'{page.url.split("?")[0]}')
    expect(page.get_by_test_id('folder-show-photos')).to_have_count(0)
    stub.assert_fail_closed()


def test_a_folder_the_server_does_not_filter_by_yet_says_so_in_the_servers_words(
    stub, page, app_url
):
    _open(stub, page, app_url)
    page.goto(f'{app_url}{LIBRARY_URL}?folder=source%2Fnas')
    sentence = NOT_YET.format(family='folder')
    expect(page.get_by_text(sentence)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('button', name='Retry')).to_be_visible()
    # Asking again is refused again: the next step is to take the filter off.
    page.get_by_role('button', name='Take the filters off').click()
    expect(page).to_have_url(re.compile(r'/library$'))
    expect(page.get_by_test_id('error-state')).to_have_count(0)
    stub.assert_fail_closed()


def test_more_folders_load_by_scrolling(stub, page, app_url):
    _open(stub, page, app_url, page_size=3)
    scroll_to_end(page, 'folders-more')
    expect(_rows(page)).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_an_empty_level_says_why_and_what_to_do(stub, page, app_url):
    _open(stub, page, app_url, tree={})
    expect(page.get_by_text('No folders yet')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('link', name='Go to Photos')).to_be_visible()
    stub.assert_fail_closed()


def test_loading_shows_a_skeleton_and_a_failed_read_the_served_sentence(stub, page, app_url):
    serve_browse(stub)
    hold(stub, r'/library/folders$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{FOLDERS}')
    expect(page.get_by_test_id('folders-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_read_shows_the_served_sentence_and_retry(stub, page, app_url):
    serve_browse(stub)
    hold(stub, r'/library/folders$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{FOLDERS}')
    expect(page.get_by_text(SERVER_FAILURE['detail'])).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('button', name='Retry')).to_be_visible()


def test_at_430_nothing_scrolls_sideways_and_every_act_is_a_finger_target(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW)
    expect(_rows(page)).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for link in page.get_by_test_id('folder-photos').all():
        assert link.bounding_box()['height'] >= 44
    stub.assert_fail_closed()


def test_the_keyboard_reaches_a_folder_and_opens_it(stub, page, app_url):
    _open(stub, page, app_url)
    expect(_rows(page)).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    link = _rows(page).nth(1).get_by_test_id('folder-open')
    link.focus()
    page.keyboard.press('Enter')
    expect(page).to_have_url(re.compile(r'path=source%2Fnas$'))
    stub.assert_fail_closed()
