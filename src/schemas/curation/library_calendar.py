"""Wire models of the gallery's calendar: connected accounts and their sign-in, the calendars
(sources) of an account, the stored calendar entries, the entry-to-event matches and the holidays.

Spec: ``30_p2c_create.md`` section 7, with chapter 5's ``INTERFACE.md`` winning where they differ:
no answer holds a secret or a token (the CalDAV password is written once and never served). The
event card, the shared reason row and the match state live in ``library_create``; the base classes
and example helpers come from ``library_organise`` (one copy).

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, SecretStr

from src.schemas.curation.library_create import CalendarMatchState, EventCard, ReasonItem
from src.schemas.curation.library_organise import (
    CountedPage,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.wire_base import StoredText


CalendarProvider = Literal['google', 'ics_file', 'ics_url', 'caldav']
CalendarStatus = Literal['active', 'needs_reauth', 'disabled']
CalendarAlbumState = Literal['suggested', 'saved', 'dismissed']
CalendarAlbumMode = Literal['sync', 'add_only']
TrustOffer = Literal['disable', 'auto_accept']
MatchDecider = Literal['person', 'auto']

ACCOUNT_ID = '9f1b3d57-6c82-4e04-97a5-1d0e4c6b8a54'
SOURCE_ID = 'a3c5e7f9-1b2d-4c6e-8f0a-2b4d6e8f0a65'
MATCH_ID = 'b4d6f8a0-2c3e-4d7f-9a1b-3c5e7f9a1b76'
CALENDAR_EVENT_ID = 'c5e7a9b1-3d4f-4e80-8b2c-4d6f8a0b2c87'


class CalendarAccount(LibraryResponse):
    """A connected calendar. It never carries a secret, a token or a key."""

    model_config = example(
        account_id=ACCOUNT_ID,
        provider='google',
        display_name='anna@example.org',
        status='active',
        last_sync_at='2026-11-24T06:00:00Z',
        last_error=None,
        sources_enabled=2,
        n_events=412,
        n_matches=37,
    )

    account_id: str
    provider: CalendarProvider
    display_name: str
    status: CalendarStatus
    last_sync_at: str | None
    last_error: str | None
    sources_enabled: int = Field(description='How many of its calendars are switched on.')
    n_events: int = Field(description='Stored events a disconnect that deletes would remove.')
    n_matches: int = Field(description='Stored matches a disconnect that deletes would remove.')


class CalendarLabels(LibraryResponse):
    """The words of the calendar codes, keyed by code: an account kind, an account state, a match state, who decided a match."""

    model_config = example(
        providers={'google': 'Google'},
        states={'active': 'On'},
        match_states={'suggested': 'New'},
        decided_by={'person': 'Decided by you', 'auto': 'Accepted automatically'},
    )

    providers: dict[str, str]
    states: dict[str, str]
    match_states: dict[str, str]
    decided_by: dict[str, str] = Field(
        description='Who decided a match, by `CalendarMatch.decided_by`; null has no word.'
    )


class CalendarAccounts(LibraryResponse):
    model_config = example(
        accounts=[sample(CalendarAccount)],
        google_client_configured=True,
        labels=sample(CalendarLabels),
    )

    accounts: list[CalendarAccount]
    google_client_configured: bool = Field(
        description='False until the owner has set the Google client; the screen then says so.'
    )
    labels: CalendarLabels


class GoogleStartRequest(LibraryWire):
    """``POST {L}/calendar/accounts/google/start``."""

    model_config = example(account_id=None)

    account_id: str | None = Field(default=None, description='Set to reconnect that account.')


class OAuthStart(LibraryResponse):
    model_config = example(
        authorization_url='https://accounts.google.com/o/oauth2/v2/auth?client_id=x',
        state='b7c1',
        redirect_uri='http://127.0.0.1:41555',
        expires_at='2026-11-24T09:10:00Z',
        browser_hint='loopback',
    )

    authorization_url: str
    state: str
    redirect_uri: str
    expires_at: str
    browser_hint: Literal['loopback', 'paste']


class GoogleCompleteRequest(LibraryWire):
    """``POST {L}/calendar/accounts/google/complete``: `400 oauth_state_invalid` or
    `400 oauth_scope_missing` when refused."""

    model_config = example(redirected_url='http://127.0.0.1:41555/?state=b7c1&code=4%2F0A')

    redirected_url: str = Field(min_length=1, max_length=4_000)


class IcsUrlRequest(LibraryWire):
    """``POST {L}/calendar/accounts/ics`` with a link instead of a file (a file is multipart)."""

    model_config = example(url='https://calendar.example.org/anna.ics')

    url: str = Field(min_length=1, max_length=2_000)


class CaldavRequest(LibraryWire):
    """``POST {L}/calendar/accounts/caldav``. The password is written once and never served."""

    model_config = example(
        server_url='https://dav.example.org/',
        username='anna',
        password='app-password',  # nosec B106  example value, not a credential
    )

    server_url: StoredText = Field(min_length=1, max_length=2_000)
    username: StoredText = Field(min_length=1, max_length=200)
    password: SecretStr = Field(min_length=1, max_length=500)


class CaldavConnection(LibraryResponse):
    """``GET {L}/calendar/accounts/{account_id}/caldav``: where a CalDAV account connects and as whom,
    for the reconnect form. It never carries the password."""

    model_config = example(server_url='https://dav.example.org/', username='anna')

    server_url: str
    username: str


class CalendarDisconnectQuery(LibraryWire):
    """``DELETE {L}/calendar/accounts/{account_id}``."""

    model_config = example(purge=False, dry_run=False)

    purge: bool = Field(default=False, description='Also delete the stored events and matches.')
    dry_run: bool = Field(default=False, description='Counts only: delete nothing.')


class CalendarDisconnect(LibraryResponse):
    model_config = example(revoked=True, n_events_deleted=0, n_matches_deleted=0)

    revoked: bool
    n_events_deleted: int
    n_matches_deleted: int


class SourceTrust(LibraryResponse):
    """How the person judged the matches of one calendar, and the offer that follows."""

    model_config = example(
        n_accepted=1,
        n_rejected=9,
        rate=0.1,
        offer='disable',
        sentence='You rejected 9 of 10 matches from this calendar. Turn it off?',
    )

    n_accepted: int = Field(ge=0, description="Matches the person accepted (not the machine's).")
    n_rejected: int = Field(ge=0, description='Matches the person rejected.')
    rate: float | None = Field(ge=0, le=1, description='Accepted over decided; null with none.')
    offer: TrustOffer | None = Field(description='Null when nothing is offered.')
    sentence: str | None = Field(description='The served offer sentence; null without an offer.')


class CalendarSource(LibraryResponse):
    model_config = example(
        source_id=SOURCE_ID,
        title='Family',
        enabled=True,
        time_zone='Europe/Lisbon',
        last_synced_at='2026-11-24T06:00:00Z',
        auto_album_min_photos=None,
        auto_accept_min_score=None,
        default_auto_album_min_photos=20,
        default_auto_accept_min_score=0.85,
        trust=None,
    )

    source_id: str
    title: str
    enabled: bool
    time_zone: str
    last_synced_at: str | None
    auto_album_min_photos: int | None = Field(
        default=None,
        ge=1,
        description='Save an album suggestion with this many photos; null is off.',
    )
    auto_accept_min_score: float | None = Field(
        default=None, ge=0.5, le=1, description='Accept a match at this score or more; null is off.'
    )
    default_auto_album_min_photos: int = Field(
        ge=1, description='What the album limit starts at when the person turns the switch on.'
    )
    default_auto_accept_min_score: float = Field(
        ge=0.5, le=1, description='What the accept limit starts at when the person turns it on.'
    )
    trust: SourceTrust | None = Field(
        default=None, description='Null until the person has decided.'
    )


class CalendarSources(LibraryResponse):
    model_config = example(sources=[sample(CalendarSource)])

    sources: list[CalendarSource]


class CalendarSourceToggle(LibraryWire):
    model_config = example(source_id=SOURCE_ID, enabled=False, auto_album_min_photos=20)

    source_id: str
    enabled: bool
    auto_album_min_photos: int | None = Field(
        default=None, ge=1, description='Left out: unchanged. Null: off.'
    )
    auto_accept_min_score: float | None = Field(
        default=None, ge=0.5, le=1, description='Left out: unchanged. Null: off.'
    )
    trust_offer_dismissed: TrustOffer | None = Field(
        default=None,
        description='"Not now": the offer the person turned down, so it is not made again. '
        'Left out: unchanged. Null: forget the answer.',
    )


class CalendarSourcesPatch(LibraryWire):
    """``PATCH {L}/calendar/accounts/{account_id}/sources``."""

    model_config = example(sources=[sample(CalendarSourceToggle)])

    sources: list[CalendarSourceToggle] = Field(min_length=1, max_length=100)


class CalendarEventsQuery(PageQuery):
    """``GET {L}/calendar/events``: the window is `from` and `to`, ISO dates."""

    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={'examples': [{'from': '2026-06-01', 'to': '2026-06-30', 'limit': 100}]},
    )

    from_: str = Field(alias='from', description='ISO date, inclusive.')
    to: str = Field(description='ISO date, inclusive.')
    event_type: Literal['birthday'] | None = Field(
        default=None, description='`birthday`: only the entries a person can be linked to.'
    )


class CalendarEventRow(LibraryResponse):
    model_config = example(
        calendar_event_id=CALENDAR_EVENT_ID,
        summary='Anna`s birthday',
        start='2026-06-13',
        end='2026-06-14',
        all_day=True,
        event_type='birthday',
        source_title='Family',
    )

    calendar_event_id: str
    summary: str = Field(description='Masked for a private entry.')
    start: str = Field(description='A date for an all-day entry, else a local date-time.')
    end: str | None
    all_day: bool
    event_type: str
    source_title: str


class CalendarEntryRow(CalendarEventRow):
    """One entry of ``GET {L}/calendar/events``, with the person a birthday entry is linked to."""

    model_config = example(**sample(CalendarEventRow), person_id=None, person_name=None)

    person_id: str | None = Field(
        default=None, description='The linked person; null when none is linked.'
    )
    person_name: str | None = Field(
        default=None, description='Null when none is linked or the person is unnamed.'
    )


class CalendarEvents(CountedPage):
    model_config = page_example(events=[sample(CalendarEntryRow)])

    events: list[CalendarEntryRow]


class CalendarMatchesQuery(PageQuery):
    model_config = example(state='suggested', limit=50)

    state: CalendarMatchState = 'suggested'


class CalendarMatch(LibraryResponse):
    model_config = example(
        match_id=MATCH_ID,
        calendar_event=sample(CalendarEventRow),
        library_event=sample(EventCard),
        score=0.87,
        reasons=[sample(ReasonItem)],
        decided_by=None,
    )

    match_id: str
    calendar_event: CalendarEventRow
    library_event: EventCard
    score: float
    reasons: list[ReasonItem]
    decided_by: MatchDecider | None = Field(
        default=None, description='Who accepted or rejected it; null while suggested.'
    )


class CalendarMatches(CountedPage):
    model_config = page_example(matches=[sample(CalendarMatch)])

    matches: list[CalendarMatch]


class CalendarMatchResult(LibraryResponse):
    """The answer of `POST {L}/calendar/matches/{match_id}/accept` and `/reject`."""

    model_config = example(state='accepted')

    state: CalendarMatchState


class BirthdayLinkRequest(LibraryWire):
    """``PUT {L}/calendar/events/{calendar_event_id}/person``: "this is that person's birthday"."""

    model_config = example(person_id='7d2f9a10-5b3c-4e6a-8c1d-0a9b8c7d6e5f')

    person_id: str | None = Field(
        description='A person of the people list; null clears the link.',
    )


class BirthdayLink(LibraryResponse):
    model_config = example(
        calendar_event_id=CALENDAR_EVENT_ID,
        person_id='7d2f9a10-5b3c-4e6a-8c1d-0a9b8c7d6e5f',
        n_entries=4,
    )

    calendar_event_id: str
    person_id: str | None
    n_entries: int = Field(description='How many entries of the series now hold the link.')


class HolidaysQuery(LibraryWire):
    model_config = example(year=2026)

    year: int = Field(ge=1900, le=2200)


class Holiday(LibraryResponse):
    model_config = example(date='2026-04-25', name='Freedom Day')

    date: str
    name: str


class Holidays(LibraryResponse):
    model_config = example(country='PT', subdivision=None, holidays=[sample(Holiday)])

    country: str | None = Field(description='Null while no holiday country is set.')
    subdivision: str | None
    holidays: list[Holiday]


class HolidayPlace(LibraryResponse):
    model_config = example(code='PT', name='Portugal')

    code: str = Field(
        description='What the library setting stores: an ISO 3166-1 alpha-2 country code, or a region code.'
    )
    name: str = Field(
        description='What a person reads. A few regions are coded by their name, so the code is the name.'
    )


class HolidayCountries(LibraryResponse):
    model_config = example(countries=[sample(HolidayPlace)])

    countries: list[HolidayPlace] = Field(description='Every country with holidays, in name order.')


class HolidayRegions(LibraryResponse):
    model_config = example(country='US', regions=[{'code': 'CA', 'name': 'California'}])

    country: str
    regions: list[HolidayPlace] = Field(
        description='The regions of the country with holidays of their own, in name order; empty when it has none.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
