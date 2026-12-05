"""Events and trips: the grid of cards with the kind switch kept in the address, paging, the
calendar entry that names an event, one event with its chapters and things, Update events and
Rebuild all events, and each screen's loading, empty and failed state."""

from __future__ import annotations

from calendar_stub import serve_calendar
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import reach_end
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
EVENTS = f'{LIBRARY_URL}/events'


def _open(page, app_url, path=EVENTS, ready='events-grid', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready)).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _writes(stub, method):
    return [(path, body) for (m, path, body) in stub.calls if m == method]


def test_the_sidebar_lists_events_and_trips_in_the_collections_group(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    nav = page.get_by_test_id('sidebar-nav')
    expect(nav.get_by_role('link', name='Events and trips')).to_have_attribute(
        'aria-current', 'page'
    )


def test_the_cards_show_what_the_server_says_with_its_total(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Events and trips')
    expect(page.get_by_text(f'{len(data.events)} events found in your photos')).to_be_visible()
    cards = page.get_by_test_id('event-card')
    expect(cards).to_have_count(len(data.events))
    first = cards.first
    expect(first).to_contain_text(data.events[0]['title'])
    title = first.locator('p').first
    expect(title).to_have_attribute('title', data.events[0]['title'])
    assert 'line-clamp-2' in title.get_attribute('class')
    expect(first).to_contain_text('Sintra, Portugal')
    expect(first).to_contain_text('20 photos')
    expect(first).to_have_attribute('href', f'{EVENTS}/{data.events[0]["event_id"]}')
    trip = cards.filter(has_text='Trip to Porto')
    expect(trip.get_by_text('Trip', exact=True)).to_be_visible()


def test_the_kind_switch_asks_the_server_and_lives_in_the_address(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    page.get_by_role('radio', name='Trips').click()
    expect(page.get_by_test_id('event-card')).to_have_count(len(data.of_kind('trip')))
    assert page.url.endswith('/events?kind=trip')
    page.reload()
    expect(page.get_by_role('radio', name='Trips')).to_be_checked(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('event-card')).to_have_count(len(data.of_kind('trip')))
    page.get_by_role('radio', name='All').click()
    expect(page.get_by_test_id('event-card')).to_have_count(len(data.events))
    assert '?kind' not in page.url


def test_more_events_are_read_by_cursor(stub, page, app_url):
    serve_calendar(stub, n_events=70, n_trips=10)
    _open(page, app_url)
    expect(page.get_by_test_id('show-more-count')).to_have_text('Showing 48 of 80 events')
    reach_end(page, page.get_by_role('feed', name='Events and trips'), 80)
    expect(page.get_by_test_id('events-more')).to_have_count(0)


def test_a_matched_event_names_its_calendar_entry(stub, page, app_url):
    data = serve_calendar(stub)
    data.events[0]['calendar_match'] = {'summary': 'Anna`s birthday', 'state': 'accepted'}
    _open(page, app_url)
    first = page.get_by_test_id('event-card').first
    expect(first).to_contain_text('Anna`s birthday')
    expect(first).to_contain_text('Accepted')


def test_an_event_of_one_stretch_has_no_chapters_section(stub, page, app_url):
    # A single chapter only repeats the date and count already in the header.
    data = serve_calendar(stub)
    one = data.events[0]
    data.one_stretch.add(one['event_id'])
    _open(page, app_url)
    page.get_by_test_id('event-card').first.click()
    expect(page.get_by_role('heading', level=1)).to_have_text(
        one['title'], timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('event-chapters')).to_have_count(0)


def test_an_event_opens_with_its_chapters_and_things(stub, page, app_url):
    data = serve_calendar(stub)
    data.events[0]['calendar_match'] = {'summary': 'Anna`s birthday', 'state': 'accepted'}
    _open(page, app_url)
    page.get_by_test_id('event-card').first.click()
    expect(page.get_by_role('heading', level=1)).to_have_text(
        data.events[0]['title'], timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('event-chapters').get_by_role('listitem')).to_have_count(2)
    expect(page.get_by_test_id('event-things')).to_contain_text('Beach')
    expect(page.get_by_text('Anna`s birthday')).to_be_visible()
    photos = page.get_by_test_id('event-photos').get_by_test_id('photo-tile')
    expect(photos.first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    reach_end(
        page,
        page.get_by_test_id('event-photos').get_by_role('feed'),
        data.events[0]['photo_count'],
    )
    page.get_by_test_id('page-back').click()
    expect(page.get_by_test_id('events-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_update_events_follows_the_job_and_reads_the_list_again(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    page.get_by_test_id('update-events').click()
    expect(page.get_by_text('Events are up to date')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _writes(stub, 'POST')[-1] == (
        '/curation/projects/holiday/library/events/rebuild',
        {'scope': 'incremental'},
    )
    page.get_by_test_id('rebuild-events').click()
    expect(page.get_by_text('Events are up to date').nth(1)).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert _writes(stub, 'POST')[-1][1] == {'scope': 'full'}


def test_no_events_offers_the_one_next_step(stub, page, app_url):
    serve_calendar(stub, n_events=0, n_trips=0)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{EVENTS}')
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('No events and trips yet', timeout=ACTION_TIMEOUT_MS)
    expect(page.locator('.btn-primary')).to_have_count(1)
    expect(empty.locator('.btn-primary')).to_have_count(1)


def test_no_trips_offers_all_events_not_a_second_primary(stub, page, app_url):
    serve_calendar(stub, n_trips=0)
    _open(page, app_url, f'{EVENTS}?kind=trip', ready='empty-state')
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('No trips yet')
    empty.get_by_role('button', name='Show all events and trips').click()
    expect(page.get_by_test_id('events-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_loading_list_draws_the_grid_and_a_failed_one_says_what_to_do(stub, page, app_url):
    serve_calendar(stub)
    hold(stub, r'/library/events$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{EVENTS}')
    expect(page.get_by_test_id('events-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', level=1)).to_have_text('Events and trips')

    serve_calendar(stub)
    hold(stub, r'/library/events$', fail=True)
    page.goto(f'{app_url}{EVENTS}')
    error = page.get_by_test_id('error-state')
    expect(error).to_contain_text('Your events did not load', timeout=ACTION_TIMEOUT_MS)
    expect(error.get_by_role('button', name='Retry')).to_be_visible()


def test_a_failed_event_can_be_tried_again(stub, page, app_url):
    data = serve_calendar(stub)
    one = data.events[0]['event_id']
    hold(stub, rf'/library/events/{one}$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{EVENTS}/{one}')
    error = page.get_by_test_id('error-state')
    expect(error).to_contain_text('This event did not load', timeout=ACTION_TIMEOUT_MS)
    expect(error.get_by_role('button', name='Retry')).to_be_visible()


def test_at_430_px_the_grid_fits_and_the_acts_are_44_px_high(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for test_id in ('update-events', 'rebuild-events'):
        box = page.get_by_test_id(test_id).bounding_box()
        assert box and box['height'] >= 44, (test_id, box)
    page.get_by_test_id('event-card').first.click()
    expect(page.get_by_test_id('event-chapters')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
