"""Calendars: connect Google Calendar on both sign-in paths (the browser returns on its own, or the
address is pasted), the reconnect banner, ICS files and links, the calendars of an account, the
matches to review, disconnecting, and the return from Google on the root page."""

from __future__ import annotations

import re

from calendar_stub import (
    GOOGLE_AUTH_HOST,
    GOOGLE_ID,
    SENTENCE_CANCELLED,
    SENTENCE_STALE_SIGN_IN,
    SOURCE_WORK,
    STATE,
    needs_reauth,
    serve_calendar,
)
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
CALENDARS = f'{LIBRARY_URL}/calendars'
RETURN = f'/?state={STATE}&code=4%2F0A'


def _open(page, app_url, viewport=DESKTOP, path=CALENDARS):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id('calendars-page')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _google_pages(page):
    """Answers the pretend Google sign-in page and returns the list its requests are kept in."""
    seen: list[str] = []

    def answer(route):
        seen.append(route.request.url)
        route.fulfill(status=200, content_type='text/html', body='<p>Google</p>')

    page.context.route(f'{GOOGLE_AUTH_HOST}/**', answer)
    return seen


def _writes(stub, method):
    return [(path, body) for (m, path, body) in stub.calls if m == method]


def test_the_sidebar_lists_calendars_in_the_create_group(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    nav = page.get_by_test_id('sidebar-nav')
    expect(nav.get_by_text('Create', exact=True)).to_be_visible()
    expect(nav.get_by_role('link', name='Calendars')).to_have_attribute('aria-current', 'page')


def test_connected_calendars_show_their_kind_state_and_counts(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Calendars')
    rows = page.get_by_test_id('account-row')
    expect(rows).to_have_count(len(data.accounts))
    google = rows.first
    expect(google).to_contain_text('anna@example.org')
    expect(google).to_contain_text('Google Calendar')
    expect(google).to_contain_text('Connected')
    expect(google).to_contain_text('2 calendars on')
    expect(rows.nth(1)).to_contain_text('Calendar link')
    expect(rows.nth(1)).to_contain_text('1 calendar on')


def test_the_browser_that_returns_on_its_own_goes_straight_to_google(stub, page, app_url):
    serve_calendar(stub, browser_hint='loopback')
    google = _google_pages(page)
    _open(page, app_url)
    page.get_by_test_id('connect-google').click()
    dialog = page.get_by_role('dialog', name='Connect Google Calendar')
    expect(dialog).to_contain_text('another computer')
    dialog.get_by_test_id('google-continue').click()
    page.wait_for_url(f'{GOOGLE_AUTH_HOST}/**', timeout=ACTION_TIMEOUT_MS)
    assert google and STATE in google[0]
    assert _writes(stub, 'POST')[0] == (
        '/curation/projects/holiday/library/calendar/accounts/google/start',
        {'account_id': None},
    )


def test_another_computer_pastes_the_address_google_sent_it_to(stub, page, app_url):
    data = serve_calendar(stub, browser_hint='paste')
    _google_pages(page)
    _open(page, app_url)
    page.get_by_test_id('connect-google').click()
    dialog = page.get_by_role('dialog', name='Connect Google Calendar')
    with page.context.expect_page() as opened:
        dialog.get_by_test_id('google-continue').click()
    opened.value.wait_for_url(f'{GOOGLE_AUTH_HOST}/**', timeout=ACTION_TIMEOUT_MS)
    paste = dialog.get_by_test_id('google-paste')
    expect(paste).to_be_visible()
    finish = dialog.get_by_test_id('google-finish')
    expect(finish).to_be_disabled()
    address = f'http://127.0.0.1:5184/?state={STATE}&code=4%2F0A'
    paste.fill(address)
    finish.click()
    expect(dialog).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert _writes(stub, 'POST')[-1][1] == {'redirected_url': address}
    expect(page.get_by_test_id('account-row')).to_have_count(len(data.accounts))
    expect(page.get_by_text('Google Calendar is connected')).to_be_visible()


def test_a_sign_in_the_server_refuses_says_why_and_can_be_tried_again(stub, page, app_url):
    serve_calendar(stub, browser_hint='paste')
    _google_pages(page)
    stub.on(
        'POST',
        r'/library/calendar/accounts/google/complete$',
        (400, {'detail': {'error': 'oauth_state_invalid', 'message': SENTENCE_STALE_SIGN_IN}}),
    )
    _open(page, app_url)
    page.get_by_test_id('connect-google').click()
    dialog = page.get_by_role('dialog', name='Connect Google Calendar')
    with page.context.expect_page():
        dialog.get_by_test_id('google-continue').click()
    dialog.get_by_test_id('google-paste').fill('http://127.0.0.1:5184/?state=x&code=y')
    dialog.get_by_test_id('google-finish').click()
    expect(dialog.get_by_test_id('google-error')).to_have_text(SENTENCE_STALE_SIGN_IN)
    expect(dialog.get_by_test_id('google-finish')).to_be_enabled()


def test_without_the_google_client_the_screen_says_so_and_ics_still_works(stub, page, app_url):
    serve_calendar(stub, google_client_configured=False)
    _open(page, app_url)
    connect = page.get_by_test_id('connect-google')
    expect(connect).to_be_disabled()
    expect(connect).to_have_attribute('title', 'Google sign-in is not set up on this server')
    expect(page.get_by_test_id('google-not-configured')).to_contain_text('Calendar files and links')
    expect(page.get_by_test_id('add-ics')).to_be_enabled()


def test_the_primary_act_is_the_one_that_works(stub, page, app_url):
    serve_calendar(stub, google_client_configured=False)
    _open(page, app_url)
    expect(page.get_by_test_id('add-ics')).to_have_class(re.compile(r'btn-primary'))
    expect(page.get_by_test_id('connect-google')).not_to_have_class(re.compile(r'btn-primary'))
    expect(page.locator('.btn-primary')).to_have_count(1)


def test_an_ics_file_is_added_with_a_press_and_a_link_too(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    before = len(data.accounts)
    page.get_by_test_id('add-ics').click()
    dialog = page.get_by_role('dialog', name='Add a calendar file or link')
    expect(dialog.get_by_test_id('ics-add')).to_be_disabled()
    dialog.get_by_test_id('ics-file').set_input_files(
        {
            'name': 'holidays.ics',
            'mimeType': 'text/calendar',
            'buffer': b'BEGIN:VCALENDAR\nEND:VCALENDAR',
        }
    )
    dialog.get_by_test_id('ics-add').click()
    expect(dialog).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('account-row')).to_have_count(before + 1)
    assert data.uploads == ['file']

    page.get_by_test_id('add-ics').click()
    dialog = page.get_by_role('dialog', name='Add a calendar file or link')
    dialog.get_by_role('radio', name='Link').click()
    dialog.get_by_test_id('ics-url').fill('https://calendar.example.org/anna.ics')
    dialog.get_by_test_id('ics-add').click()
    expect(dialog).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert data.uploads == ['file', 'link']
    assert _writes(stub, 'POST')[-1][1] == {'url': 'https://calendar.example.org/anna.ics'}


def test_a_connection_that_needs_reconnecting_shows_a_banner_with_one_primary(stub, page, app_url):
    serve_calendar(stub, accounts=[needs_reauth()])
    google = _google_pages(page)
    _open(page, app_url)
    banner = page.get_by_test_id('reconnect-banner')
    expect(banner).to_contain_text('anna@example.org needs to be reconnected')
    expect(banner).to_contain_text('Google no longer accepts this connection.')
    expect(page.locator('.btn-primary')).to_have_count(1)
    banner.get_by_role('button', name='Reconnect').click()
    page.get_by_role('dialog', name='Reconnect Google Calendar').get_by_test_id(
        'google-continue'
    ).click()
    page.wait_for_url(f'{GOOGLE_AUTH_HOST}/**', timeout=ACTION_TIMEOUT_MS)
    assert google
    assert _writes(stub, 'POST')[0] == (
        '/curation/projects/holiday/library/calendar/accounts/google/start',
        {'account_id': GOOGLE_ID},
    )


def test_the_calendars_of_an_account_are_switched_on_and_off_at_once(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    row = page.get_by_test_id('account-row').first
    row.get_by_test_id('account-sources-toggle').click()
    work = row.get_by_role('checkbox', name='Work')
    expect(work).not_to_be_checked(timeout=ACTION_TIMEOUT_MS)
    expect(row.get_by_role('checkbox', name='Family')).to_be_checked()
    work.check()
    expect(page.get_by_text('Work is on')).to_be_visible()
    assert _writes(stub, 'PATCH')[-1][1] == {
        'sources': [
            {
                'source_id': SOURCE_WORK,
                'enabled': True,
                'auto_album_min_photos': None,
                'auto_accept_min_score': None,
            }
        ]
    }
    expect(row).to_contain_text('3 calendars on')
    assert data.sources[GOOGLE_ID][1]['enabled'] is True


def test_sync_now_follows_the_job_and_says_when_it_is_done(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    page.get_by_test_id('account-sync').first.click()
    expect(page.get_by_text('anna@example.org is up to date')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )


def test_matches_are_reviewed_one_by_one_with_the_served_reasons(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    rows = page.get_by_test_id('match-row')
    expect(rows).to_have_count(3)
    first = rows.first
    expect(first).to_contain_text('Anna`s birthday')
    expect(first).to_contain_text('Photos inside the entry')
    expect(first).to_contain_text('92%')
    first.get_by_test_id('match-accept').click()
    expect(page.get_by_text('Match accepted')).to_be_visible()
    expect(rows).to_have_count(2)
    assert _writes(stub, 'POST')[-1][0].endswith('/library/calendar/matches/m-0/accept')
    rows.first.get_by_test_id('match-reject').click()
    expect(rows).to_have_count(1)
    page.get_by_role('radio', name='Accepted').click()
    expect(rows).to_have_count(len(data.matches['accepted']))
    expect(rows.first.get_by_test_id('match-reject')).to_be_visible()


def test_disconnecting_asks_once_and_says_what_was_deleted(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    before = len(data.accounts)
    page.get_by_test_id('account-disconnect').first.click()
    dialog = page.get_by_role('dialog', name='Disconnect anna@example.org')
    dialog.get_by_role('radio', name='Delete the 412 stored events and 37 matches too').click()
    dialog.get_by_test_id('disconnect-confirm').click()
    expect(page.get_by_text('42 events and 7 matches deleted')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('account-row')).to_have_count(before - 1)
    assert data.disconnected == [(GOOGLE_ID, True)]


def test_the_return_from_google_on_the_root_page_ends_on_the_calendars_page(stub, page, app_url):
    serve_calendar(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{RETURN}')
    expect(page.get_by_test_id('calendars-page')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.url.endswith('/p/holiday/library/calendars')
    path, body = _writes(stub, 'POST')[-1]
    assert path.endswith('/library/calendar/accounts/google/complete')
    assert STATE in body['redirected_url'] and 'code=4%2F0A' in body['redirected_url']
    assert 'code' not in page.url


def test_a_sign_in_cancelled_at_google_ends_on_calendars_with_the_servers_sentence(
    stub, page, app_url
):
    serve_calendar(stub)
    stub.on(
        'POST',
        r'/library/calendar/accounts/google/complete$',
        (400, {'detail': {'error': 'oauth_cancelled', 'message': SENTENCE_CANCELLED}}),
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/?error=access_denied&state={STATE}')
    expect(page.get_by_test_id('calendars-page')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text(SENTENCE_CANCELLED)).to_be_visible()
    assert page.url.endswith('/p/holiday/library/calendars')
    assert 'error=access_denied' in _writes(stub, 'POST')[-1][1]['redirected_url']


def test_a_return_no_library_can_finish_carries_no_sign_in_query_on(stub, page, app_url):
    serve_calendar(stub)
    # An unlisted library is read by its slug, as it may sit past the served page; none is there.
    stub.on(
        'GET',
        r'/projects/nowhere$',
        (404, {'detail': {'error': 'not_found', 'message': 'No such project'}}),
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/?state=nowhere.Zr9kPq&code=4%2F0A')
    # The served default project is a library: its home is the Photos screen, not a dashboard.
    page.wait_for_url('**/p/holiday/library', timeout=ACTION_TIMEOUT_MS)
    assert 'state' not in page.url and 'code' not in page.url
    assert _writes(stub, 'POST') == []


def test_a_loading_page_draws_the_rows_not_a_blank(stub, page, app_url):
    serve_calendar(stub)
    hold(stub, r'/library/calendar/accounts$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CALENDARS}')
    expect(page.get_by_test_id('calendars-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', level=1)).to_have_text('Calendars')


def test_a_failed_read_says_what_to_do_and_can_be_retried(stub, page, app_url):
    serve_calendar(stub)
    hold(stub, r'/library/calendar/accounts$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CALENDARS}')
    error = page.get_by_test_id('error-state')
    expect(error).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(error).to_contain_text('Your calendars did not load')
    expect(error.get_by_role('button', name='Retry')).to_be_visible()


def test_no_calendars_offers_the_one_next_step(stub, page, app_url):
    serve_calendar(stub, accounts=[])
    _open(page, app_url)
    empty = page.get_by_test_id('empty-state').first
    expect(empty).to_contain_text('No calendars connected')
    expect(empty.locator('.btn-primary')).to_have_count(1)
    expect(page.locator('.btn-primary')).to_have_count(1)


def test_at_430_px_nothing_scrolls_sideways_and_the_acts_are_44_px_high(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url, NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for test_id in ('connect-google', 'add-ics'):
        box = page.get_by_test_id(test_id).bounding_box()
        assert box and box['height'] >= 44, (test_id, box)
    page.get_by_test_id('account-sources-toggle').first.click()
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_more_matches_are_read_by_cursor_and_each_links_to_its_event(stub, page, app_url):
    data = serve_calendar(stub, n_matches=60)
    _open(page, app_url)
    rows = page.get_by_test_id('match-row')
    expect(rows).to_have_count(50)
    expect(rows.first.get_by_role('link')).to_have_attribute(
        'href', f'{LIBRARY_URL}/events/{data.matches["suggested"][0]["library_event"]["event_id"]}'
    )
    page.get_by_test_id('matches-more').scroll_into_view_if_needed()
    expect(rows).to_have_count(60, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('matches-more')).to_have_count(0)


def test_a_dialog_closes_with_cancel_or_escape_and_focus_goes_back_to_what_opened_it(
    stub, page, app_url
):
    serve_calendar(stub)
    _open(page, app_url)
    opener = page.get_by_test_id('add-ics')
    opener.click()
    dialog = page.get_by_role('dialog', name='Add a calendar file or link')
    dialog.get_by_role('button', name='Cancel').click()
    expect(dialog).to_have_count(0)
    expect(opener).to_be_focused()
    opener.click()
    expect(dialog).to_be_visible()
    page.keyboard.press('Escape')
    expect(dialog).to_have_count(0)
    expect(opener).to_be_focused()


def test_the_matches_have_their_own_loading_and_failed_state(stub, page, app_url):
    serve_calendar(stub)
    hold(stub, r'/library/calendar/matches$', fail=False)
    _open(page, app_url)
    expect(page.get_by_test_id('matches-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('account-row').first).to_be_visible()

    serve_calendar(stub)
    hold(stub, r'/library/calendar/matches$', fail=True)
    page.goto(f'{app_url}{CALENDARS}')
    error = page.get_by_test_id('calendar-matches').get_by_test_id('error-state')
    expect(error).to_contain_text('The matches did not load', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('account-row').first).to_be_visible()
