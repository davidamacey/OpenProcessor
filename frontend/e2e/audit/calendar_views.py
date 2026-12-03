"""Views of the create screens of lane L-CF1, on `library/calendar_stub.py`: Calendars (connected
accounts, the connect and disconnect dialogs, the reconnect banner, the matches), Events and
trips, one event, and the library settings. Each screen has its loading, empty, failed and full states; dialogs and open
panels are states of their screen, shown by a reveal. `build()` is called by
`states.all_views()`; it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


STEP_TIMEOUT_MS = 15_000


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    cal = load('library.calendar_stub')
    places = load('library.stub_places_search')
    url = load('library.stub_data').LIBRARY_URL

    def served(**scenario: Any) -> Callable[[Any], None]:
        return lambda stub: cal.serve_calendar(stub, **scenario)

    def held(path: str, *, fail: bool, **scenario: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            cal.serve_calendar(stub, **scenario)
            places.hold(stub, path, fail=fail)

        return run

    def press(test_id: str, then: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(test_id).first.click()
            page.locator(then).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

        return run

    def google_paste(page: Any) -> None:
        page.context.route(
            f'{cal.GOOGLE_AUTH_HOST}/**',
            lambda route: route.fulfill(status=200, content_type='text/html', body='<p>Google</p>'),
        )
        page.get_by_test_id('connect-google').click()
        with page.context.expect_page():
            page.get_by_test_id('google-continue').click()
        page.get_by_test_id('google-paste').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def google_refused(stub: Any) -> None:
        cal.serve_calendar(stub, browser_hint='paste')
        body = {'error': 'oauth_state_invalid', 'message': cal.SENTENCE_STALE_SIGN_IN}
        stub.on(
            'POST',
            r'/library/calendar/accounts/google/complete$',
            (400, {'detail': body}),
        )

    def refuse_paste(page: Any) -> None:
        google_paste(page)
        page.get_by_test_id('google-paste').fill('http://127.0.0.1:5184/?state=x&code=y')
        page.get_by_test_id('google-finish').click()
        page.get_by_test_id('google-error').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def switch_on(page: Any) -> None:
        press('account-sources-toggle', '[data-testid=source-switches]')(page)
        page.get_by_test_id('switch-auto_album_min_photos').first.check()
        page.get_by_test_id('limit-auto_album_min_photos').first.wait_for(
            state='visible', timeout=STEP_TIMEOUT_MS
        )

    accounts = '[data-testid=account-row]'
    calendars = View(
        'library-calendars',
        f'{url}/calendars',
        (
            State('full', served(), accounts),
            State('empty', served(accounts=[]), '[data-testid=empty-state]'),
            State(
                'loading',
                held(r'/library/calendar/accounts$', fail=False),
                '[data-testid=calendars-loading]',
            ),
            State(
                'failed',
                held(r'/library/calendar/accounts$', fail=True),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
            State(
                'reconnect', served(accounts=[cal.needs_reauth()]), '[data-testid=reconnect-banner]'
            ),
            State(
                'google-not-set-up',
                served(google_client_configured=False),
                '[data-testid=google-not-configured]',
            ),
            State('many', served(n_matches=40), accounts),
            State(
                'switches-on',
                served(),
                accounts,
                switch_on,
            ),
            State(
                'trust-offer-disable',
                served(offer='disable'),
                accounts,
                press('account-sources-toggle', '[data-testid=trust-offer]'),
            ),
            State(
                'trust-offer-accept',
                served(offer='auto_accept'),
                accounts,
                press('account-sources-toggle', '[data-testid=trust-offer]'),
            ),
            State(
                'sources-open',
                served(),
                accounts,
                press('account-sources-toggle', '[data-testid=source-row]'),
            ),
            State(
                'matches-failed',
                held(r'/library/calendar/matches$', fail=True),
                '[data-testid=calendar-matches] [data-testid=error-state]',
                expects_failures=True,
            ),
            State(
                'connect-dialog',
                served(),
                accounts,
                press('connect-google', '[data-testid=google-continue]'),
            ),
            State('connect-paste', served(browser_hint='paste'), accounts, google_paste),
            State('connect-refused', google_refused, accounts, refuse_paste, expects_failures=True),
            State('ics-dialog', served(), accounts, press('add-ics', '[data-testid=ics-add]')),
            State(
                'disconnect-dialog',
                served(),
                accounts,
                press('account-disconnect', '[data-testid=disconnect-confirm]'),
            ),
        ),
    )

    suggestions = View(
        'library-calendars-suggestions',
        f'{url}/calendars',
        (
            State('full', served(), '[data-testid=suggestion-row]'),
            State('many', served(n_albums=14), '[data-testid=suggestion-row]'),
            State('empty', served(n_albums=0), '[data-testid=album-suggestions]'),
            State(
                'loading',
                held(r'/library/calendar/albums$', fail=False),
                '[data-testid=suggestions-loading]',
            ),
            State(
                'failed',
                held(r'/library/calendar/albums$', fail=True),
                '[data-testid=album-suggestions] [data-testid=error-state]',
                expects_failures=True,
            ),
        ),
    )

    events = View(
        'library-events',
        f'{url}/events',
        (
            State('full', served(), '[data-testid=event-card]'),
            State('empty', served(n_events=0, n_trips=0), '[data-testid=empty-state]'),
            State(
                'loading',
                held(r'/library/events$', fail=False),
                '[data-testid=events-loading]',
            ),
            State(
                'failed',
                held(r'/library/events$', fail=True),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
            State('many', served(n_events=120, n_trips=30), '[data-testid=event-card]'),
        ),
    )

    one = cal.event_card(0)['event_id']

    def matched(stub: Any) -> None:
        data = cal.serve_calendar(stub)
        data.events[0]['calendar_match'] = {'summary': 'Anna`s birthday', 'state': 'accepted'}

    def suggested(stub: Any) -> None:
        data = cal.serve_calendar(stub)
        data.extras[one] = {'note': None, 'note_suggestion': 'Dinner at six', 'revision': 2}

    def noted(stub: Any) -> None:
        data = cal.serve_calendar(stub)
        data.extras[one] = {'note': 'Grandma came for the cake.', 'revision': 2}

    def stale_note(stub: Any) -> None:
        cal.serve_calendar(stub)
        stub.on('PATCH', rf'/library/events/{one}$', (409, {'detail': cal.SENTENCE_STALE_EVENT}))

    def write_note(page: Any) -> None:
        area = page.get_by_test_id('note-text')
        area.fill('A new note')
        area.press('Control+Enter')
        page.get_by_test_id('note-error').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    event = View(
        'library-event',
        f'{url}/events/{one}',
        (
            State('full', served(), '[data-testid=event-chapters]'),
            State('with-calendar-entry', matched, '[data-testid=event-chapters]'),
            State('with-note', noted, '[data-testid=event-note]'),
            State('note-suggestion', suggested, '[data-testid=note-suggestion]'),
            State(
                'note-refused',
                stale_note,
                '[data-testid=event-note]',
                write_note,
                expects_failures=True,
            ),
            State(
                'loading',
                held(rf'/library/events/{one}$', fail=False),
                '[data-testid=event-loading]',
            ),
            State(
                'failed',
                held(rf'/library/events/{one}$', fail=True),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
        ),
    )

    album_id = cal.ALBUM_ID

    def album_page(stub: Any) -> None:
        cal.serve_calendar(stub, with_album_page=True)

    def album_held(*, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            cal.serve_calendar(stub, with_album_page=True)
            places.hold(stub, rf'/library/smart_albums/{cal.ALBUM_ID}$', fail=fail)

        return run

    calendar_album = View(
        'library-calendar-album',
        f'{url}/smart-albums/{album_id}',
        (
            State('full', album_page, '[data-testid=album-mode-toggle]'),
            State(
                'mode-open',
                album_page,
                '[data-testid=album-mode-toggle]',
                press('album-mode-toggle', '[data-testid=album-mode-sync]'),
            ),
            State(
                'add-photos',
                album_page,
                '[data-testid=add-to-album]',
                press('add-to-album', '[data-testid=add-photo-check]'),
            ),
            State('loading', album_held(fail=False), '[data-testid=smart-album-loading]'),
            State(
                'failed',
                album_held(fail=True),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
        ),
    )

    def stale(stub: Any) -> None:
        cal.serve_calendar(stub)
        stub.on(
            'PATCH',
            r'/library/settings$',
            (409, {'detail': cal.SENTENCE_STALE_SETTINGS}),
        )

    def switch(page: Any) -> None:
        page.get_by_test_id('setting-memories-enabled').click()
        page.get_by_test_id('settings-error').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    form = '[data-testid=things-reason]'
    settings = View(
        'library-settings',
        f'{url}/settings',
        (
            State('full', served(), form),
            State('things-off', served(things_on=False), form),
            State(
                'loading',
                held(r'/library/settings$', fail=False),
                '[data-testid=settings-loading]',
            ),
            State(
                'failed',
                held(r'/library/settings$', fail=True),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
            State('change-refused', stale, form, switch, expects_failures=True),
        ),
    )
    return [calendars, suggestions, events, event, calendar_album, settings]
