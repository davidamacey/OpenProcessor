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
from collections_stub import serve_collections
from encoder_stub import serve_encoder
from fixtures.wire import library_model, privacy_settings
from holiday_stub import serve_holiday_places
from stub_data import LIBRARY_PREFIX, serve_library, tile
from stub_places_search import suggestions


GOOGLE_AUTH_HOST = 'https://accounts.example.test'
STATE = 'holiday.Zr9kPq'
GOOGLE_ID = 'acct-google'
ICS_ID = 'acct-ics'
SOURCE_FAMILY = 'src-family'
SOURCE_WORK = 'src-work'
ALBUM_ID = 'alb-saved'
SUGGESTION_SENTENCE = 'You rejected 9 of 10 matches from this calendar. Turn it off?'
ACCEPT_SENTENCE = 'You accepted 10 of 10 matches from this calendar. Accept its matches for you?'
SENTENCE_STALE_EVENT = 'The event changed since you opened it. Reload and try again.'
SENTENCE_NO_PHOTOS = 'That entry has no photos to make an album from.'
SENTENCE_CANCELLED = 'The Google sign-in was canceled; nothing was connected.'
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


def trust(offer: str | None) -> dict[str, Any] | None:
    """A source's `SourceTrust`: the served sentence of the offer, or none."""
    if offer is None:
        return None
    return library_model(
        'SourceTrust',
        offer=offer,
        sentence=SUGGESTION_SENTENCE if offer == 'disable' else ACCEPT_SENTENCE,
        **(
            {'n_accepted': 1, 'n_rejected': 9, 'rate': 0.1}
            if offer == 'disable'
            else {'n_accepted': 10, 'n_rejected': 0, 'rate': 1.0}
        ),
    )


def entry(i: int = 0, **over: Any) -> dict[str, Any]:
    """One `CalendarEventRow`: a dated entry of a calendar."""
    day = 3 + i * 7
    return library_model(
        'CalendarEventRow',
        calendar_event_id=f'ce-album-{i}',
        summary=('Easter weekend', 'Midsummer party', 'Lisbon trip', 'Granny`s 80th')[i % 4],
        start=f'2026-04-{day:02d}',
        end=f'2026-04-{day + 2:02d}',
        all_day=True,
        **over,
    )


def album_card(i: int, **over: Any) -> dict[str, Any]:
    """One `CalendarAlbumCard`: a suggestion for the entry `entry(i)`."""
    e = entry(i)
    return library_model(
        'CalendarAlbumCard',
        smart_album_id=f'alb-sug-{i}',
        title=e['summary'],
        state='suggested',
        calendar_event=e,
        photo_count=20 + i * 9,
        cover_url=f'{LIBRARY_PREFIX}/library/photos/p202406-{i:05d}/thumbnail',
        **over,
    )


def calendar_album(**over: Any) -> dict[str, Any]:
    """The `SmartAlbum` of a calendar entry, saved, in the collections stub's list."""
    return library_model(
        'SmartAlbum',
        smart_album_id=ALBUM_ID,
        title='Easter weekend',
        kind='calendar_album',
        state='saved',
        mode='sync',
        calendar_event=entry(0),
        count=14,
        n_added=2,
        n_removed=1,
        pinned=False,
        cover_url=None,
        **over,
    )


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
    albums: list[dict[str, Any]] = field(default_factory=list)
    album: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, dict[str, Any]] = field(default_factory=dict)
    answered: list[tuple[str, str]] = field(default_factory=list)
    created: list[dict[str, Any]] = field(default_factory=list)
    album_writes: list[tuple[str, Any]] = field(default_factory=list)
    offer: str | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    dismissed: list[str | None] = field(default_factory=list)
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
    n_albums: int = 3,
    offer: str | None = None,
    with_album_page: bool = False,
) -> CalendarData:
    """Serve a library project and the create routes; returns what is served. `accounts` is the
    served list (the wire example's connected Google account and an ICS link when left out).
    `n_albums` suggestions are served; `offer` puts a trust offer on the Family calendar;
    `with_album_page` also serves the collections routes and one saved calendar album, for its
    page."""
    collections = serve_collections(stub) if with_album_page else serve_library(stub)
    served = [account(), ics_account()] if accounts is None else accounts
    events = [event_card(i) for i in range(n_events)] + [
        event_card(i, 'trip') for i in range(n_trips)
    ]
    data = CalendarData(
        accounts=served,
        sources={
            GOOGLE_ID: [
                {**source(SOURCE_FAMILY, 'Family'), 'trust': trust(offer)},
                source(SOURCE_WORK, 'Work', enabled=False),
                source('src-birthdays', 'Birthdays'),
            ],
            ICS_ID: [source('src-ics', 'Town events')],
        },
        matches={
            'suggested': [match(f'm-{i}', i) for i in range(n_matches)],
            'accepted': [
                {**match('m-done', 3), 'decided_by': 'auto'},
                {**match('m-you', 4), 'decided_by': 'person'},
            ],
            'rejected': [],
        },
        events=events,
        settings=library_model(
            'LibrarySettings',
            home_inferred=PLACE_NAMES['country:PT'],
            home_inferred_since='2025-03-04',
        ),
        things=things_status(things_on),
        google_client_configured=google_client_configured,
        browser_hint=browser_hint,
        offer=offer,
    )
    data.albums = [album_card(i) for i in range(n_albums)]
    data.album = calendar_album()
    data.candidates = [
        library_model(
            'MemoryCandidate',
            image_id=f'cand-{i}',
            alt=f'Photo cand-{i}',
            mark='You took it out' if i == 1 else None,
        )
        for i in range(3)
    ]
    if with_album_page:
        collections.smart_albums.append(data.album)
    _serve_accounts(stub, data)
    _serve_albums(stub, data)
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
                    answered = 'trust_offer_dismissed' in change
                    row.update(
                        {
                            k: v
                            for k, v in change.items()
                            if k not in ('source_id', 'trust_offer_dismissed')
                        }
                    )
                    if answered:
                        data.dismissed.append(change['trust_offer_dismissed'])
                        row['trust'] = trust(
                            None if change['trust_offer_dismissed'] is not None else data.offer
                        )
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
    stub.on(
        'GET',
        rf'{base}/(?P<id>[^/]+)/caldav$',
        lambda *_: library_model('CaldavConnection'),
    )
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


def _serve_albums(stub: Any, data: CalendarData) -> None:
    def listing(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        start = int(query.get('cursor', ['0'])[0])
        end = min(len(data.albums), start + int(query.get('limit', ['12'])[0]))
        return library_model(
            'CalendarAlbums',
            albums=data.albums[start:end],
            total=len(data.albums),
            total_capped=False,
            total_unknown=False,
            next_cursor=str(end) if end < len(data.albums) else None,
        )

    def answer(verb: str, state: str) -> Any:
        def run(_request: Any, match: Any) -> Any:
            data.answered.append((verb, match['id']))
            data.albums[:] = [a for a in data.albums if a['smart_album_id'] != match['id']]
            return library_model('SmartAlbum', smart_album_id=match['id'], state=state)

        return run

    def create(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        data.created.append(body)
        if body['calendar_event_id'] == 'ce-none':
            return (409, {'detail': SENTENCE_NO_PHOTOS})
        return (
            201,
            library_model(
                'SmartAlbum',
                smart_album_id='alb-new',
                title='Easter weekend',
                kind='calendar_album',
                mode=body['mode'],
            ),
        )

    def mode(request: Any, _match: Any) -> Any:
        data.album['mode'] = request.post_data_json['mode']
        data.album_writes.append(('mode', data.album['mode']))
        return data.album

    def take_out(request: Any, _match: Any) -> Any:
        ids = request.post_data_json['image_ids']
        data.album_writes.append(('remove', ids))
        data.album['n_removed'] += len(ids)
        return library_model(
            'SmartAlbumTakeOut', album=data.album, n_photos=len(ids), op_id='op-takeout-1'
        )

    def candidates(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        start = int(query.get('cursor', ['0'])[0])
        end = min(len(data.candidates), start + 2)
        return library_model(
            'SmartAlbumCandidates',
            smart_album_id=ALBUM_ID,
            photos=data.candidates[start:end],
            next_cursor=str(end) if end < len(data.candidates) else None,
        )

    def add(request: Any, _match: Any) -> Any:
        ids = request.post_data_json['image_ids']
        data.album_writes.append(('add', ids))
        data.album['n_added'] += len(ids)
        return data.album

    base = r'/library/calendar/albums'
    stub.on('GET', rf'{base}$', listing)
    stub.on('POST', rf'{base}$', create)
    stub.on('POST', rf'{base}/(?P<id>[^/]+)/save$', answer('save', 'saved'))
    stub.on('POST', rf'{base}/(?P<id>[^/]+)/dismiss$', answer('dismiss', 'dismissed'))
    stub.on('PATCH', r'/library/smart_albums/(?P<id>[^/]+)/mode$', mode)
    stub.on('POST', r'/library/smart_albums/(?P<id>[^/]+)/photos/remove$', take_out)
    stub.on('POST', r'/library/smart_albums/(?P<id>[^/]+)/photos$', add)
    stub.on('GET', r'/library/smart_albums/(?P<id>[^/]+)/candidates$', candidates)


def birthday_entry(**over: Any) -> dict[str, Any]:
    return {
        **library_model(
            'CalendarEntryRow',
            calendar_event_id='entry-birthday',
            summary='Anna`s birthday',
            start='2027-03-04',
            event_type='birthday',
            source_title='Birthdays',
        ),
        **over,
    }


def _serve_events(stub: Any, data: CalendarData) -> None:
    stub.on(
        'GET',
        r'/library/calendar/events$',
        lambda _r, _m: library_model('CalendarEvents', events=[birthday_entry()], next_cursor=None),
    )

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
        detail_ = event_detail(card, **data.extras.get(card['event_id'], {}))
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

    def patch(request: Any, match: Any) -> Any:
        body = request.post_data_json
        card = next(e for e in data.events if e['event_id'] == match['id'])
        extra = data.extras.setdefault(card['event_id'], {'note': None, 'revision': 2})
        if body['expected_revision'] != extra['revision']:
            return (409, {'detail': SENTENCE_STALE_EVENT})
        extra.update(note=body['note'] or None, revision=extra['revision'] + 1)
        return event_detail(card, **extra)

    stub.on('PATCH', r'/library/events/(?P<id>[^/]+)$', patch)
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
    serve_holiday_places(stub)
    stub.on('PATCH', r'/library/settings$', patch)
    stub.on('GET', r'/library/meanings/status$', lambda *_: data.things)
    # The Privacy section reads the privacy settings.
    stub.on('GET', r'/privacy$', lambda *_: privacy_settings())
    stub.on(
        'GET',
        r'/library/search/suggest$',
        lambda request, _match: {
            'items': suggestions(parse_qs(urlparse(request.url).query)['q'][0])
        },
    )
