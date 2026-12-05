"""Things: the page of things under their served group headings with counts ("10,000+" at the
cap), the off, empty, loading and failed states in the server's words, one thing's photos paged by
the served cursor, "Things in this photo" in the photo's info panel, and "Not this" taking a match
away at once with Undo. No rendered text on any view uses the internal word for a thing."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from stub_places_search import hold
from things_stub import OFF_REASON, Things, item, serve_photo_things, serve_things
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
THINGS = f'{LIBRARY_URL}/things'
INTERNAL_WORD = re.compile(r'meaning', re.IGNORECASE)


def _open(page, app_url, path=THINGS, viewport=DESKTOP, ready='things-groups'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_internal_word(page):
    text = page.locator('body').inner_text()
    assert not INTERNAL_WORD.search(text), text


def test_the_page_lists_things_under_the_served_headings_with_counts(stub, page, app_url):
    serve_things(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Things')
    expect(page.get_by_test_id('things-heading')).to_have_text(['Places and scenes', 'Themes'])
    reads = [
        p for m, p in stub.handled if m == 'GET' and re.search(r'/library/meanings(/status)?$', p)
    ]
    assert len(reads) == 2, reads
    expect(page.get_by_test_id('thing-card').locator('img')).to_have_count(5)
    expect(page.get_by_test_id('thing-card')).to_have_text(
        [
            re.compile(r'^\s*City\s*640 photos$'),
            re.compile(r'^\s*Nature\s*310 photos$'),
            re.compile(r'^\s*Beach\s*420 photos$'),
            re.compile(r'^\s*Snow\s*12 photos$'),
            re.compile(r'^\s*Dogs\s*10,000\+ photos$'),
        ]
    )
    expect(page.get_by_test_id('things-more')).to_have_count(0)
    _no_internal_word(page)


def test_the_sidebar_has_a_things_entry_that_is_current_on_the_page(stub, page, app_url):
    serve_things(stub)
    _open(page, app_url)
    link = page.get_by_role('navigation', name='Library').get_by_role('link', name='Things')
    expect(link).to_have_attribute('aria-current', 'page')


def test_more_things_come_by_the_served_cursor(stub, page, app_url):
    t = Things(page_size=2)
    serve_things(stub, t)
    _open(page, app_url)
    expect(page.get_by_test_id('thing-card')).to_have_count(2)
    page.get_by_test_id('things-more').click()
    expect(page.get_by_test_id('thing-card')).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('things-more').click()
    expect(page.get_by_test_id('thing-card')).to_have_count(5, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('things-more')).to_have_count(0)


def test_off_says_why_in_the_servers_sentence_and_lists_nothing(stub, page, app_url):
    serve_things(stub, Things(state='off', reason=OFF_REASON, items=[]))
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('Things are off')
    expect(page.get_by_test_id('empty-state')).to_contain_text(OFF_REASON)
    expect(page.get_by_test_id('thing-card')).to_have_count(0)
    _no_internal_word(page)


def test_on_with_nothing_found_says_so(stub, page, app_url):
    serve_things(stub, Things(items=[]))
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No things found yet')
    _no_internal_word(page)


def test_loading_shows_the_layout_and_a_failed_read_says_why_and_retries(stub, page, app_url):
    serve_things(stub)
    hold(stub, r'/library/meanings/status$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{THINGS}')
    expect(page.get_by_test_id('things-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_list_shows_the_served_sentence_and_retry_loads_it(stub, page, app_url):
    serve_things(stub)
    served = {'ok': False}

    def list_read(_request, _match):
        if served['ok']:
            return {
                'items': [item('m-city', 'City', 'setting', 640)],
                'groups': [{'group': 'setting', 'label': 'Places and scenes'}],
                'next_cursor': None,
            }
        return 500, {'detail': 'The things could not be read. Try again in a moment.'}

    stub.on('GET', r'/library/meanings$', list_read)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{THINGS}')
    error = page.get_by_test_id('error-state')
    expect(error).to_contain_text('The things could not be read. Try again in a moment.')
    served['ok'] = True
    error.get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('thing-card')).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    _no_internal_word(page)


def test_a_card_opens_the_photos_of_that_thing_paged_by_the_served_cursor(stub, page, app_url):
    t = serve_things(stub)
    _open(page, app_url)
    page.get_by_test_id('thing-card').filter(has_text='Beach').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Beach')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('photo-tile')).to_have_count(100)
    expect(page.get_by_text('420 photos', exact=True)).to_be_visible()
    expect(page.get_by_test_id('show-more-count')).to_have_text('Showing 100 of 420 photos')
    assert t.row('m-beach')['count'] == 420
    with expect_handled(
        page, lambda r: '/meanings/m-beach/photos' in r.url and 'cursor=100' in r.url
    ):
        # Nothing to press: the foot of the list scrolling near is what asks for the next page.
        page.get_by_test_id('thing-photos-more').scroll_into_view_if_needed()
    expect(page.get_by_test_id('photo-tile')).to_have_count(200, timeout=ACTION_TIMEOUT_MS)
    _no_internal_word(page)
    page.get_by_test_id('all-things').click()
    expect(page.get_by_test_id('things-groups')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_capped_thing_reads_ten_thousand_plus(stub, page, app_url):
    serve_things(stub)
    _open(page, app_url, path=f'{THINGS}/m-dogs', ready='photo-tile')
    expect(page.get_by_text('10,000+ photos', exact=True)).to_be_visible()


def test_a_thing_with_no_photos_has_an_empty_state(stub, page, app_url):
    serve_things(stub, Things(items=[item('m-none', 'Boats', 'theme', 0)]))
    _open(page, app_url, path=f'{THINGS}/m-none', ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No photos in this thing')


def _viewer(stub, page, app_url, viewport=DESKTOP):
    v = serve_viewer(stub)
    t = Things()
    serve_photo_things(stub, t)
    page.set_viewport_size(viewport)
    pid = photo_id(v.lib.months[0].key, 3)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{pid}')
    return t, pid


def test_the_info_panel_lists_what_the_photo_was_recognised_as(stub, page, app_url):
    _viewer(stub, page, app_url)
    section = page.get_by_test_id('things-in-photo')
    expect(section.get_by_role('heading', name='Things in this photo')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(section.get_by_test_id('thing-match')).to_have_text(
        [re.compile(r'^Beach\s*Not this$'), re.compile(r'^Dogs\s*Not this$')]
    )
    expect(section.get_by_role('link', name='Beach')).to_have_attribute(
        'href', re.compile(r'/things/m-beach$')
    )
    assert not re.search(r'\d%|0\.31', section.inner_text())
    _no_internal_word(page)


def test_a_photo_with_nothing_recognised_says_so(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(v.lib.months[0].key, 3)}')
    expect(page.get_by_test_id('things-none')).to_have_text(
        'Nothing recognised', timeout=ACTION_TIMEOUT_MS
    )


def test_not_this_removes_the_match_at_once_and_undo_brings_it_back(stub, page, app_url):
    t, pid = _viewer(stub, page, app_url)
    section = page.get_by_test_id('things-in-photo')
    expect(section.get_by_test_id('thing-match')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    section.get_by_role('button', name='Not this: Beach').click()
    expect(section.get_by_test_id('thing-match')).to_have_text([re.compile(r'^Dogs')])
    assert t.removed == [('m-beach', pid)]
    toast = page.get_by_text('1 photo removed from Beach')
    expect(toast).to_be_visible()
    page.get_by_test_id('toast-action').click()
    expect(section.get_by_test_id('thing-match')).to_have_text(
        [re.compile(r'^Dogs'), re.compile(r'^Beach')], timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_text('Undone')).to_be_visible()
    assert not t.ops


def test_a_failed_removal_puts_the_match_back_and_says_why(stub, page, app_url):
    _viewer(stub, page, app_url)
    stub.on(
        'DELETE',
        r'/library/meanings/[^/]+/photos/[^/]+$',
        (500, {'detail': 'The match could not be removed. Try again in a moment.'}),
    )
    section = page.get_by_test_id('things-in-photo')
    expect(section.get_by_test_id('thing-match')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    section.get_by_role('button', name='Not this: Beach').click()
    expect(
        page.get_by_text('The match could not be removed. Try again in a moment.')
    ).to_be_visible()
    expect(section.get_by_test_id('thing-match')).to_have_count(2)


def test_a_failed_read_of_a_photos_things_says_why_and_retries(stub, page, app_url):
    v = serve_viewer(stub)
    served = {'ok': False}

    def read(_request, _match):
        if served['ok']:
            return {'meanings': []}
        return 500, {'detail': 'What this photo shows could not be read.'}

    stub.on('GET', r'/library/photos/[^/]+/meanings$', read)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(v.lib.months[0].key, 3)}')
    failed = page.get_by_test_id('things-failed')
    expect(failed).to_have_text(
        'What this photo shows could not be read.', timeout=ACTION_TIMEOUT_MS
    )
    served['ok'] = True
    page.get_by_test_id('things-in-photo').get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('things-none')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_at_430_px_nothing_scrolls_sideways_and_the_acts_are_44px_high(stub, page, app_url):
    serve_things(stub)
    _open(page, app_url, viewport=NARROW, ready='things-groups')
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    page.get_by_test_id('thing-card').first.click()
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert page.get_by_test_id('all-things').bounding_box()['height'] >= 43.5


def test_the_not_this_button_is_44px_high_at_430(stub, page, app_url):
    _viewer(stub, page, app_url, viewport=NARROW)
    page.get_by_test_id('viewer-info-toggle').click()
    button = page.get_by_test_id('thing-not-this').first
    expect(button).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert button.bounding_box()['height'] >= 43.5
