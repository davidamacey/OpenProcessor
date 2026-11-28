"""Stub data for the calendar, events and library-settings screens: connected calendars with their
sources, the matches between calendar entries and events, events and trips, the library settings
and the state of "things in photos", on the create routes of `contracts/ts/libraryWire.ts`.

Bodies are the examples of the generated wire models with the fields a state needs changed (an
override key a model lacks raises, as in `fixtures.wire.library_model`). `serve_calendar(stub)` serves the
library shell and every route; it returns the `CalendarData` a test reads to know what is on screen
and what was written (`stub.calls` holds every write). A test overrides a route with a later
`stub.on(...)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from fixtures.contract import job


# The shared library stub sits beside this file; the audit loads this module as `library.calendar_stub`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoder_stub import serve_encoder
from fixtures.wire import library_model
from stub_data import LIBRARY_PREFIX, serve_library, tile
from stub_places_search import suggestions


GOOGLE_AUTH_HOST = 'https://accounts.example.test'
STATE = 'holiday.Zr9kPq'
GOOGLE_ID = 'acct-google'
ICS_ID = 'acct-ics'
SOURCE_FAMILY = 'src-family'
SOURCE_WORK = 'src-work'
SENTENCE_CANCELLED = 'The Google sign-in was cancelled; nothing was connected.'
SENTENCE_STALE_SIGN_IN = 'That sign-in has expired. Press Connect Google Calendar to start again.'
SENTENCE_STALE_SETTINGS = 'The settings changed since you opened them. Reload and try again.'

PLACE_NAMES = {
    'country:PT': {'key': 'country:PT', 'name': 'Portugal'},
    'country:ES': {'key': 'country:ES', 'name': 'Spain'},
}
TRIP_TITLES = ('Trip to Porto', 'Easter in Faro', 'Week in the Algarve', 'Autumn in Coimbra')
EVENT_TITLES = (
    'Saturday in Sintra',
    'Anna`s birthday',
    'Market day',
    'Lunch by the river',
    'Evening walk in Lisbon',
    'Football in the park',
)


def account(account_id: str = GOOGLE_ID, **over: Any) -> dict[str, Any]:
    """One `CalendarAccount`; the wire example is a connected Google account."""
    return library_model('CalendarAccount', account_id=account_id, **over)


def needs_reauth(**over: Any) -> dict[str, Any]:
    return account(
        status='needs_reauth',
        last_error='Google no longer accepts this connection.',
        **over,
    )


def ics_account(**over: Any) -> dict[str, Any]:
    return account(
        ICS_ID,
        provider='ics_url',
        display_name='calendar.example.org',
        sources_enabled=1,
        **over,
    )


def source(source_id: str, title: str, *, enabled: bool = True) -> dict[str, Any]:
    return library_model('CalendarSource', source_id=source_id, title=title, enabled=enabled)


def event_card(i: int, kind: str = 'event', **over: Any) -> dict[str, Any]:
    """One `EventCard`; `i` makes its title, date and count different from the others."""
    titles = TRIP_TITLES if kind == 'trip' else EVENT_TITLES
    day = 1 + (i * 3) % 27
    month = 1 + (i * 5) % 12
    return library_model(
        'EventCard',
        **{
            'event_id': f'ev-{kind}-{i:03d}',
            'kind': kind,
            'title': f'{titles[i % len(titles)]}'
            if i < len(titles)
            else f'{titles[i % len(titles)]} {i}',
            'start_local': f'2026-{month:02d}-{day:02d}T10:00:00',
            'end_local': f'2026-{month:02d}-{day + (3 if kind == "trip" else 0):02d}T18:30:00',
            'photo_count': 20 + i * 7,
            'cover_url': f'{LIBRARY_PREFIX}/library/photos/p202406-{i:05d}/thumbnail',
            'place_label': ('Sintra, Portugal', 'Porto, Portugal', 'Faro, Portugal')[i % 3],
            'calendar_match': None,
            **over,
        },
    )


def event_detail(card: dict[str, Any], **over: Any) -> dict[str, Any]:
    return library_model(
        'Event',
        **{
            **card,
            'chapters': [
                library_model(
                    'EventChapter',
                    start_local=card['start_local'],
                    end_local=card['start_local'][:11] + '12:00:00',
                    photo_count=card['photo_count'] - 5,
                ),
                library_model(
                    'EventChapter',
                    start_local=card['start_local'][:11] + '14:00:00',
                    end_local=card['end_local'],
                    photo_count=5,
                ),
            ],
            'meanings': [library_model('EventMeaning')],
            **over,
        },
    )


def match(match_id: str, i: int = 0) -> dict[str, Any]:
    """One `CalendarMatch` between a calendar entry and an event."""
    return library_model(
        'CalendarMatch',
        match_id=match_id,
        calendar_event=library_model(
            'CalendarEventRow',
            calendar_event_id=f'ce-{match_id}',
            summary=('Anna`s birthday', 'Dinner at Zé`s', 'Market day')[i % 3],
        ),
        library_event=event_card(i, calendar_match=None),
    )


@dataclass
class CalendarData:
    """What `serve_calendar` serves and what the screens changed."""

    accounts: list[dict[str, Any]]
    sources: dict[str, list[dict[str, Any]]]
    matches: dict[str, list[dict[str, Any]]]
    events: list[dict[str, Any]]
    settings: dict[str, Any]
    things: dict[str, Any]
    google_client_configured: bool = True
    one_stretch: set[str] = field(default_factory=set)  # event ids that are a single chapter
    browser_hint: str = 'loopback'
    next_account: int = 1
    uploads: list[str] = field(default_factory=list)
    disconnected: list[tuple[str, bool]] = field(default_factory=list)

    def of_kind(self, kind: str | None) -> list[dict[str, Any]]:
        return [e for e in self.events if kind is None or e['kind'] == kind]


def serve_calendar(
    stub: Any,
    *,
    accounts: list[dict[str, Any]] | None = None,
    n_events: int = 12,
    n_trips: int = 4,
    n_matches: int = 3,
    google_client_configured: bool = True,
    browser_hint: str = 'loopback',
    things_on: bool = True,
) -> CalendarData:
    """Serve a library project and the create routes; returns what is served. `accounts` is the
    served list (the wire example's connected Google account and an ICS link when left out)."""
    serve_library(stub)
    served = [account(), ics_account()] if accounts is None else accounts
    events = [event_card(i) for i in range(n_events)] + [
        event_card(i, 'trip') for i in range(n_trips)
    ]
    data = CalendarData(
        accounts=served,
        sources={
            GOOGLE_ID: [
                source(SOURCE_FAMILY, 'Family'),
                source(SOURCE_WORK, 'Work', enabled=False),
                source('src-birthdays', 'Birthdays'),
            ],
            ICS_ID: [source('src-ics', 'Town events')],
        },
        matches={
            'suggested': [match(f'm-{i}', i) for i in range(n_matches)],
            'accepted': [match('m-done', 3)],
            'rejected': [],
        },
        events=events,
        settings=library_model('LibrarySettings'),
        things=things_status(things_on),
        google_client_configured=google_client_configured,
        browser_hint=browser_hint,
    )
    _serve_accounts(stub, data)
    _serve_matches(stub, data)
    _serve_events(stub, data)
    _serve_settings(stub, data)
    serve_encoder(stub)
    return data


def things_status(on: bool = True) -> dict[str, Any]:
    if on:
        # The wire example's sentence names "meanings"; the screens say "things", so the stub's does.
        return library_model(
            'MeaningStatus',
            reason='Things in photos are measured for this library`s picture model.',
        )
    return library_model(
        'MeaningStatus',
        state='off',
        reason='Things in photos are off: no photo has a stored picture vector yet.',
        model=None,
        n_meanings=0,
        n_not_measured=0,
        last_run_at=None,
    )


def _oauth_start(data: CalendarData) -> dict[str, Any]:
    return library_model(
        'OAuthStart',
        authorization_url=f'{GOOGLE_AUTH_HOST}/o/oauth2/auth?state={STATE}',
        state=STATE,
        browser_hint=data.browser_hint,
    )


def _find(data: CalendarData, account_id: str) -> dict[str, Any]:
    return next(a for a in data.accounts if a['account_id'] == account_id)


def _serve_accounts(stub: Any, data: CalendarData) -> None:
    base = r'/library/calendar/accounts'

    def listing(_request: Any, _match: Any) -> Any:
        return library_model(
            'CalendarAccounts',
            accounts=data.accounts,
            google_client_configured=data.google_client_configured,
        )

    def connected(_request: Any, _match: Any) -> Any:
        new = account(f'acct-new-{data.next_account}', display_name='anna@example.org')
        data.next_account += 1
        data.accounts.append(new)
        data.sources[new['account_id']] = [source(f'src-{new["account_id"]}', 'Family')]
        return new

    def complete(_request: Any, match: Any) -> Any:
        return connected(_request, match)

    def ics(request: Any, _match: Any) -> Any:
        body = request.post_data or ''
        data.uploads.append('file' if 'filename=' in body else 'link')
        added = account(
            f'acct-new-{data.next_account}',
            provider='ics_file' if 'filename=' in body else 'ics_url',
            display_name='holidays.ics',
            sources_enabled=1,
        )
        data.next_account += 1
        data.accounts.append(added)
        data.sources[added['account_id']] = [source(f'src-{added["account_id"]}', 'Holidays')]
        return added

    def disconnect(request: Any, match: Any) -> Any:
        purge = parse_qs(urlparse(request.url).query).get('purge') == ['true']
        data.disconnected.append((match['id'], purge))
        data.accounts[:] = [a for a in data.accounts if a['account_id'] != match['id']]
        return library_model(
            'CalendarDisconnect',
            revoked=True,
            n_events_deleted=42 if purge else 0,
            n_matches_deleted=7 if purge else 0,
        )

    def sources(_request: Any, match: Any) -> Any:
        return library_model('CalendarSources', sources=data.sources[match['id']])

    def toggle(request: Any, match: Any) -> Any:
        for change in request.post_data_json['sources']:
            for row in data.sources[match['id']]:
                if row['source_id'] == change['source_id']:
                    row['enabled'] = change['enabled']
        _find(data, match['id'])['sources_enabled'] = sum(
            1 for r in data.sources[match['id']] if r['enabled']
        )
        return library_model('CalendarSources', sources=data.sources[match['id']])

    def sync(_request: Any, _match: Any) -> Any:
        return (
            202,
            {
                'kind': 'library_calendar_sync',
                'kind_label': 'Calendar sync',
                'id': 'job-sync',
                'label': 'Calendar sync',
                'started_at': None,
                'slug': 'holiday',
                'display_name': 'Holiday photos',
            },
        )

    stub.on('GET', rf'{base}$', listing)
    stub.on('POST', rf'{base}/google/start$', lambda *_: _oauth_start(data))
    stub.on('POST', rf'{base}/google/complete$', complete)
    stub.on('POST', rf'{base}/ics$', ics)
    stub.on('DELETE', rf'{base}/(?P<id>[^/]+)$', disconnect)
    stub.on('GET', rf'{base}/(?P<id>[^/]+)/sources$', sources)
    stub.on('PATCH', rf'{base}/(?P<id>[^/]+)/sources$', toggle)
    stub.on('POST', rf'{base}/(?P<id>[^/]+)/sync$', sync)
    stub.on('GET', r'/jobs/job-sync$', job('job-sync', 'completed', kind='library_calendar_sync'))


def _serve_matches(stub: Any, data: CalendarData) -> None:
    def listing(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        rows = data.matches[query.get('state', ['suggested'])[0]]
        start = int(query.get('cursor', ['0'])[0])
        end = min(len(rows), start + int(query.get('limit', ['50'])[0]))
        return library_model(
            'CalendarMatches',
            matches=rows[start:end],
            total=len(rows),
            total_capped=False,
            total_unknown=False,
            next_cursor=str(end) if end < len(rows) else None,
        )

    def decide(state: str) -> Any:
        def run(_request: Any, match: Any) -> Any:
            for rows in data.matches.values():
                for row in list(rows):
                    if row['match_id'] == match['id']:
                        rows.remove(row)
                        data.matches[state].append(row)
            return library_model('CalendarMatchResult', state=state)

        return run

    stub.on('GET', r'/library/calendar/matches$', listing)
    stub.on('POST', r'/library/calendar/matches/(?P<id>[^/]+)/accept$', decide('accepted'))
    stub.on('POST', r'/library/calendar/matches/(?P<id>[^/]+)/reject$', decide('rejected'))


def _serve_events(stub: Any, data: CalendarData) -> None:
    def listing(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        rows = data.of_kind(query.get('kind', [None])[0])
        start = int(query.get('cursor', ['0'])[0])
        end = min(len(rows), start + int(query.get('limit', ['50'])[0]))
        return library_model(
            'Events',
            events=rows[start:end],
            total=len(rows),
            total_capped=False,
            total_unknown=False,
            next_cursor=str(end) if end < len(rows) else None,
        )

    def detail(_request: Any, match: Any) -> Any:
        card = next(e for e in data.events if e['event_id'] == match['id'])
        detail_ = event_detail(card)
        if card['event_id'] in data.one_stretch:
            detail_['chapters'] = detail_['chapters'][:1]
        return detail_

    def event_photos(_request: Any, match: Any) -> Any:
        card = next(e for e in data.events if e['event_id'] == match['id'])
        return library_model(
            'TimelinePhotos',
            bucket='',
            photos=[tile('2026-06', i, 'June') for i in range(card['photo_count'])],
            total=card['photo_count'],
            total_capped=False,
            total_unknown=False,
            next_cursor=None,
        )

    stub.on('GET', r'/library/events$', listing)
    stub.on('GET', r'/library/events/(?P<id>[^/]+)/photos$', event_photos)
    stub.on('GET', r'/library/events/(?P<id>[^/]+)$', detail)
    stub.on(
        'POST',
        r'/library/events/rebuild$',
        (
            202,
            {
                'kind': 'library_events_build',
                'kind_label': 'Events update',
                'id': 'job-events',
                'label': 'Events update',
                'started_at': None,
                'slug': 'holiday',
                'display_name': 'Holiday photos',
            },
        ),
    )
    stub.on(
        'GET', r'/jobs/job-events$', job('job-events', 'completed', kind='library_events_build')
    )


def _serve_settings(stub: Any, data: CalendarData) -> None:
    def read(_request: Any, _match: Any) -> Any:
        return data.settings

    def patch(request: Any, _match: Any) -> Any:
        body = dict(request.post_data_json)
        if body.pop('expected_revision') != data.settings['revision']:
            return (409, {'detail': SENTENCE_STALE_SETTINGS})
        place = body.pop('home_place', ...)
        if place is not ...:
            data.settings['home_place'] = None if place is None else PLACE_NAMES[place]
        data.settings.update(body)
        data.settings['revision'] += 1
        return data.settings

    stub.on('GET', r'/library/settings$', read)
    stub.on('PATCH', r'/library/settings$', patch)
    stub.on('GET', r'/library/meanings/status$', lambda *_: data.things)
    stub.on(
        'GET',
        r'/library/search/suggest$',
        lambda request, _match: {
            'items': suggestions(parse_qs(urlparse(request.url).query)['q'][0])
        },
    )
