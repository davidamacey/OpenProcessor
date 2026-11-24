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
                'sources-open',
                served(),
                accounts,
                press('account-sources-toggle', '[data-testid=source-row]'),
            ),
            State(
                'matches-failed',
                held(r'/library/calendar/matches$', fail=True),
                accounts,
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

    event = View(
        'library-event',
        f'{url}/events/{one}',
        (
            State('full', served(), '[data-testid=event-chapters]'),
            State('with-calendar-entry', matched, '[data-testid=event-chapters]'),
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
    return [calendars, events, event, settings]
