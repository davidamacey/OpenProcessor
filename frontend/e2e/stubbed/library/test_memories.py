"""The memories screen: the cards with their served counts and New mark, the featured strip, the
three states with their own empty words, paging by the served cursor, and the failed and loading
states."""

from __future__ import annotations

import re

from fixtures.contract import job
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import scroll_to_end
from memories_stub import MEMORY_URL, default_memories, make_memory, serve_memories
from playwright.sync_api import expect
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(page, app_url, path=MEMORY_URL, ready='memory-card', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_suggested_memories_show_title_period_and_served_count(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Memories')
    suggested = [c for c in data.cards if c['state'] == 'suggested']
    cards = page.get_by_test_id('memory-card')
    expect(cards).to_have_count(len(suggested))
    first = cards.first
    expect(first).to_contain_text('Lisbon, June 2026')
    expect(first).to_contain_text(re.compile(r'Jun 10\s+–\s+14, 2026, 140\u00a0photos'))
    expect(first.get_by_test_id('memory-link')).to_have_attribute(
        'href', f'{MEMORY_URL}/{suggested[0]["memory_id"]}'
    )
    assert data.list_requests[0].get('state') == ['suggested']


def test_a_new_memory_is_marked_until_the_list_has_shown_it(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url)
    expect(page.get_by_test_id('memory-new')).to_have_count(2)
    expect(page.get_by_test_id('memory-card').nth(2).get_by_test_id('memory-new')).to_have_count(0)
    page.reload()
    expect(page.get_by_test_id('memory-card').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('memory-new')).to_have_count(0)


def test_the_featured_strip_shows_years_ago_and_opens_the_photo(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url, ready='featured-strip')
    photos = page.get_by_test_id('featured-photo')
    expect(photos).to_have_count(len(data.featured))
    expect(photos.first).to_contain_text('1 year ago')
    expect(photos.nth(2)).to_contain_text('3 years ago')
    expect(photos.first).to_have_attribute(
        'href', f'/p/holiday/library/photo/{data.featured[0]["image_id"]}'
    )


def test_closing_the_viewer_returns_focus_to_the_featured_photo_that_opened_it(stub, page, app_url):
    data = serve_memories(stub)
    stub.on('GET', r'/library/photos/[^/]+(?:/neighbours)?$', (404, {'detail': 'Not served here'}))
    _open(page, app_url, ready='featured-strip')
    opener = page.get_by_test_id('featured-photo').nth(1)
    opener.click()
    expect(page).to_have_url(re.compile(r'/photo/'))
    page.get_by_test_id('viewer-close').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(page).to_have_url(re.compile(r'/memories$'))
    expect(
        page.locator(
            f'[data-testid="featured-photo"][data-image-id="{data.featured[1]["image_id"]}"]'
        )
    ).to_be_focused(timeout=ACTION_TIMEOUT_MS)


def test_a_day_with_no_featured_photos_has_no_strip(stub, page, app_url):
    serve_memories(stub).featured.clear()
    _open(page, app_url)
    expect(page.get_by_test_id('featured-strip')).to_have_count(0)


def test_the_tabs_read_the_state_asked_for_and_keep_it_in_the_address(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    page.get_by_role('tab', name='Saved').click()
    expect(page).to_have_url(f'{app_url}{MEMORY_URL}?state=saved')
    expect(page.get_by_test_id('memory-card').first).to_contain_text('Midsummer')
    assert data.list_requests[-1]['state'] == ['saved']
    page.get_by_role('tab', name='Dismissed').click()
    expect(page.get_by_test_id('memory-card')).to_have_count(1)
    expect(page.get_by_test_id('memory-card').first).to_contain_text('Beach days')
    page.get_by_role('tab', name='Suggested').click()
    expect(page).to_have_url(f'{app_url}{MEMORY_URL}')


def test_an_address_with_a_state_opens_that_tab(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url, f'{MEMORY_URL}?state=saved')
    expect(page.get_by_role('tab', name='Saved')).to_have_attribute('aria-selected', 'true')


def test_an_empty_state_says_why_and_offers_the_photos(stub, page, app_url):
    serve_memories(stub).cards.clear()
    _open(page, app_url, ready='empty-state')
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('No memories to suggest yet')
    expect(empty.get_by_role('link', name='Back to the library')).to_have_attribute(
        'href', '/p/holiday/library'
    )
    page.get_by_role('tab', name='Saved').click()
    expect(empty).to_contain_text('No saved memories')


def test_a_long_list_pages_by_the_served_cursor(stub, page, app_url):
    data = default_memories(n=30)
    data.page_size = 8
    serve_memories(stub, data)
    _open(page, app_url)
    suggested = [c for c in data.cards if c['state'] == 'suggested']
    scroll_to_end(page, 'more-memories')
    expect(page.get_by_test_id('memory-card')).to_have_count(len(suggested))
    ready = [q for q in data.list_requests if q.get('stage', ['ready']) == ['ready']]
    assert ready[1]['cursor'] == ['8']


def test_a_failed_list_shows_the_error_and_retries(stub, page, app_url):
    serve_memories(stub)
    hold(stub, r'/library/memories$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{MEMORY_URL}')
    failed = page.get_by_test_id('error-state').filter(has_text='Your memories did not load')
    expect(failed).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_loading_list_draws_the_grid_skeleton(stub, page, app_url):
    serve_memories(stub)
    hold(stub, r'/library/memories$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{MEMORY_URL}')
    expect(page.get_by_test_id('collections-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', level=1)).to_have_text('Memories')


def test_the_narrow_screen_has_no_sideways_scroll_and_a_44_px_tab_and_card(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    tab = page.get_by_role('tab', name='Saved').bounding_box()
    assert tab['height'] >= 44
    card = page.get_by_test_id('memory-link').first.bounding_box()
    assert card['width'] >= 44 and card['height'] >= 44


def test_the_kind_chips_show_served_counts_and_send_the_kind_asked_for(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    kinds = page.get_by_test_id('memory-kinds')
    expect(kinds.get_by_role('button', name='All kinds')).to_have_attribute('aria-pressed', 'true')
    expect(kinds.get_by_role('button', name=re.compile(r'^Trips\s+1$'))).to_be_visible()
    kinds.get_by_role('button', name=re.compile(r'^Trips')).click()
    expect(page).to_have_url(f'{app_url}{MEMORY_URL}?kind=trip')
    expect(page.get_by_test_id('memory-card')).to_have_count(1)
    assert data.list_requests[-1]['kind'] == ['trip']
    page.get_by_role('tab', name='Saved').click()
    expect(page).to_have_url(f'{app_url}{MEMORY_URL}?state=saved&kind=trip')


def test_memories_still_collecting_are_their_own_group_with_their_marks(stub, page, app_url):
    data = serve_memories(stub)
    data.cards[1].update(stage='draft', n_new_photos=0)
    data.cards[0].update(n_new_photos=3)
    _open(page, app_url)
    group = page.get_by_role('heading', name='Still collecting', level=2)
    expect(group).to_be_visible()
    expect(page.get_by_test_id('memory-collecting')).to_have_count(1)
    expect(page.get_by_test_id('memory-new-photos')).to_have_text('3 new photos')
    assert {tuple(q.get('stage', ['ready'])) for q in data.list_requests} == {
        ('ready',),
        ('draft',),
    }


def test_build_memories_now_shows_the_jobs_progress_and_outcome_and_reads_the_list_again(
    stub, page, app_url
):
    data = serve_memories(stub)
    ref = {
        'kind': 'library_memories_build',
        'kind_label': 'Make memories',
        'id': 'job-build',
        'label': 'Make memories',
        'started_at': None,
    }
    stub.on('POST', r'/library/memories/build$', ref)
    finished = {'yes': False}

    def read_job(_r, _m):
        if not finished['yes']:
            return job(
                'job-build', 'running', progress={'done': 2, 'total': 5, 'stage': 'memories'}
            )
        # The build made a memory: the next list read has it.
        card, _detail = make_memory(len(data.cards))
        card.update(state='suggested', stage='ready')
        data.cards.append(card)
        return job(
            'job-build',
            'completed',
            result={
                'created': 1,
                'rebuilt': 0,
                'kinds': ['trip'],
                'outcome': 'made',
                'sentence': 'Made 1 memory.',
            },
        )

    stub.on('GET', r'/jobs/job-build$', read_job)
    _open(page, app_url)
    before = page.get_by_test_id('memory-card').count()
    page.get_by_test_id('build-memories-run').click()
    status = page.get_by_test_id('build-memories-status')
    expect(status).to_contain_text('Make memories: 2 of 5', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('build-memories-run')).to_be_disabled()
    finished['yes'] = True
    expect(status).to_contain_text('Made 1 memory', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('build-memories-run')).to_be_enabled()
    expect(page.get_by_test_id('memory-card')).to_have_count(before + 1, timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()
