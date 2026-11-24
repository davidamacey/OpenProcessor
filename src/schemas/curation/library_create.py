"""Wire models of the gallery's "create" phase: events, library settings, calendar, holidays,
memories and their slideshow timeline, featured photos, music, renders, and things (meanings).

Spec: ``30_p2c_create.md`` section 7, with chapter 5's ``INTERFACE.md`` winning where they differ
(sections 7, 8, 12 and 13): ids are wire ids, never integer keys; a memory carries a ``mood`` and
the kind ``period``; the detail answers of an event and of a memory carry ``meanings``; no answer
holds a secret or a token. A job route answers ``JobRefWire`` (``config_common``); the base classes
and example helpers come from ``library_organise`` (one copy).

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``. The timeline document is one model shared by the
request and the answer, so it has no field with a default (the exporter refuses a model whose
request and answer shapes differ).
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, SecretStr, model_validator

from src.schemas.curation.library_organise import (
    IMAGE_ID,
    MAX_SELECTION_IDS,
    CountedPage,
    LibraryFilter,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    PhotoTile,
    PlaceRef,
    collect_wire_models,
    example,
    page_example,
    sample,
)


EventKind = Literal['event', 'trip']
CalendarMatchState = Literal['suggested', 'accepted', 'rejected']
CalendarProvider = Literal['google', 'ics_file', 'ics_url', 'caldav']
CalendarStatus = Literal['active', 'needs_reauth', 'disabled']
MemoryKind = Literal[
    'on_this_day',
    'trip',
    'event',
    'person',
    'holiday',
    'birthday',
    'calendar',
    'theme',
    'prompt',
    'period',
]
MemoryState = Literal['suggested', 'saved', 'dismissed']
TitleSource = Literal['calendar', 'holiday', 'birthday', 'vlm', 'template', 'user']
Mood = Literal['calm', 'warm', 'upbeat']
MemoryRole = Literal['cover', 'key', 'member']
PromptLength = Literal['short', 'standard', 'long']
RenderPreset = Literal['landscape_1080p', 'portrait_1080p', 'square_1080p']
RenderStatus = Literal['queued', 'running', 'done', 'failed', 'stale']
Transition = Literal['cut', 'dissolve']
VlmTitles = Literal['off', 'hosted_text_only']
MeaningKind = Literal['theme', 'event_kind', 'utility', 'setting']
MeaningsState = Literal['on', 'off']
RebuildScope = Literal['incremental', 'full']

MAX_DETAIL_MEANINGS = 10
MAX_BUILD_PHOTOS = 1_000
MAX_TIMELINE_SHOTS = 500

EVENT_ID = '7b0c1e9a-2f4d-4a55-8d1c-3e6f9a0b1c21'
MEMORY_ID = '2c9d5e71-8a3b-4f06-b4d2-6a1e0c7f9b32'
MEANING_ID = '4e8a6c13-5d27-4b9e-a0f1-7c3d2b8e5a43'
ACCOUNT_ID = '9f1b3d57-6c82-4e04-97a5-1d0e4c6b8a54'
SOURCE_ID = 'a3c5e7f9-1b2d-4c6e-8f0a-2b4d6e8f0a65'
MATCH_ID = 'b4d6f8a0-2c3e-4d7f-9a1b-3c5e7f9a1b76'
CALENDAR_EVENT_ID = 'c5e7a9b1-3d4f-4e80-8b2c-4d6f8a0b2c87'
TRACK_ID = 'd6f8b0c2-4e5a-4f91-9c3d-5e7a9b1c3d98'
RENDER_ID = 'e7a9c1d3-5f6b-4a02-8d4e-6f8b0c2d4ea9'
JOB_ID = 'f8b0d2e4-6a7c-4b13-9e5f-7a9c1d3e5fba'
_LIB = '/curation/projects/holiday/library'
_RECT = Annotated[list[float], Field(min_length=4, max_length=4)]


# --- the things (meanings): rows of the detail answers and of the things routes -----


class PhotoMeaning(LibraryResponse):
    """One thing a photo shows (``GET {L}/photos/{photo_id}/meanings``); every kind is listed."""

    model_config = example(
        meaning_id=MEANING_ID, name='beach', label='Beach', kind='theme', score=0.31
    )

    meaning_id: str
    name: str = Field(description='The meaning`s identity, `^[a-z][a-z0-9_]{1,39}$`.')
    label: str = Field(description="The label in the library's language, else English.")
    kind: MeaningKind
    score: float = Field(description='The cosine of the photo against its best phrase.')


class EventMeaning(PhotoMeaning):
    """A thing on an event or a memory (``meanings`` of the detail answers)."""

    model_config = example(**sample(PhotoMeaning), share=0.8)

    share: float | None = Field(
        description='Group mode: the share of the event`s photos that match alone; null on a memory.'
    )


# --- events -------------------------------------------------------------------------


class CalendarMatchRef(LibraryResponse):
    model_config = example(summary='Anna`s birthday', state='accepted')

    summary: str = Field(description='Masked for a private entry.')
    state: CalendarMatchState


class EventCard(LibraryResponse):
    """One event or trip in a list."""

    model_config = example(
        event_id=EVENT_ID,
        kind='event',
        title='Saturday in Sintra',
        start_local='2026-06-13T10:02:00',
        end_local='2026-06-13T18:40:00',
        photo_count=84,
        cover_url=f'{_LIB}/photos/{IMAGE_ID}/thumbnail',
        place_label='Sintra, Portugal',
        calendar_match=sample(CalendarMatchRef),
    )

    event_id: str
    kind: EventKind
    title: str
    start_local: str
    end_local: str
    photo_count: int
    cover_url: str | None
    place_label: str | None = Field(description='Null under the location policy `drop`.')
    calendar_match: CalendarMatchRef | None


class EventChapter(LibraryResponse):
    model_config = example(
        start_local='2026-06-13T10:02:00', end_local='2026-06-13T12:30:00', photo_count=31
    )

    start_local: str
    end_local: str
    photo_count: int


class Event(EventCard):
    """``GET {L}/events/{event_id}``."""

    model_config = example(
        **sample(EventCard), chapters=[sample(EventChapter)], meanings=[sample(EventMeaning)]
    )

    chapters: list[EventChapter]
    meanings: list[EventMeaning] = Field(
        max_length=MAX_DETAIL_MEANINGS, description='Best score first; `[]` while meanings are off.'
    )


class EventsQuery(LibraryFilter, PageQuery):
    model_config = example(kind='trip', limit=50)

    kind: EventKind | None = Field(default=None, description='Events and trips when left out.')


class Events(CountedPage):
    model_config = page_example(events=[sample(EventCard)])

    events: list[EventCard]


class EventsRebuildRequest(LibraryWire):
    """``POST {L}/events/rebuild``: answers a ``JobRefWire``."""

    model_config = example(scope='incremental')

    scope: RebuildScope


# --- library settings -----------------------------------------------------------------


class LibrarySettings(LibraryResponse):
    """``GET {L}/settings``."""

    model_config = example(
        language='en',
        language_options=['en'],
        home_place=None,
        home_place_suggestion=sample(PlaceRef),
        holiday_country='PT',
        holiday_subdivision=None,
        memories_enabled=True,
        vlm_titles='off',
        calendar_store_descriptions=False,
        hide_low_quality=False,
        body_link=False,
        revision=3,
    )

    language: str = Field(description='A code of `language_options`.')
    language_options: list[str] = Field(
        description='The language codes of the title files this build ships; read only.'
    )
    home_place: PlaceRef | None
    home_place_suggestion: PlaceRef | None = Field(
        description='The most frequent night-time place; read only, set only by the person.'
    )
    holiday_country: str | None = Field(description='ISO 3166-1 alpha-2.')
    holiday_subdivision: str | None
    memories_enabled: bool
    vlm_titles: VlmTitles
    calendar_store_descriptions: bool
    hide_low_quality: bool
    body_link: bool
    revision: int


class LibrarySettingsPatch(LibraryWire):
    """``PATCH {L}/settings``: a field left out is unchanged; `home_place`, `holiday_country` and
    `holiday_subdivision` set to null are cleared. A stale `expected_revision` answers 409."""

    model_config = example(language='en', memories_enabled=False, expected_revision=3)

    language: str | None = Field(default=None, min_length=2, max_length=16)
    home_place: str | None = Field(default=None, description='A `place` filter value, or null.')
    holiday_country: str | None = Field(default=None, pattern=r'^[A-Z]{2}$')
    holiday_subdivision: str | None = Field(default=None, max_length=16)
    memories_enabled: bool | None = None
    vlm_titles: VlmTitles | None = None
    calendar_store_descriptions: bool | None = None
    hide_low_quality: bool | None = None
    body_link: bool | None = None
    expected_revision: int = Field(ge=0)

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if not self.model_fields_set - {'expected_revision'}:
            raise ValueError('give at least one setting to change')
        return self


# --- calendar ---------------------------------------------------------------------------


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
    )

    account_id: str
    provider: CalendarProvider
    display_name: str
    status: CalendarStatus
    last_sync_at: str | None
    last_error: str | None
    sources_enabled: int = Field(description='How many of its calendars are switched on.')


class CalendarLabels(LibraryResponse):
    """The words of the calendar codes, keyed by code: an account kind, an account state, a match state."""

    model_config = example(
        providers={'google': 'Google'}, states={'active': 'On'}, match_states={'suggested': 'New'}
    )

    providers: dict[str, str]
    states: dict[str, str]
    match_states: dict[str, str]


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

    server_url: str = Field(min_length=1, max_length=2_000)
    username: str = Field(min_length=1, max_length=200)
    password: SecretStr = Field(min_length=1, max_length=500)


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


class CalendarSource(LibraryResponse):
    model_config = example(
        source_id=SOURCE_ID,
        title='Family',
        enabled=True,
        time_zone='Europe/Lisbon',
        last_synced_at='2026-11-24T06:00:00Z',
    )

    source_id: str
    title: str
    enabled: bool
    time_zone: str
    last_synced_at: str | None


class CalendarSources(LibraryResponse):
    model_config = example(sources=[sample(CalendarSource)])

    sources: list[CalendarSource]


class CalendarSourceToggle(LibraryWire):
    model_config = example(source_id=SOURCE_ID, enabled=False)

    source_id: str
    enabled: bool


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


class CalendarEvents(CountedPage):
    model_config = page_example(events=[sample(CalendarEventRow)])

    events: list[CalendarEventRow]


class CalendarMatchesQuery(PageQuery):
    model_config = example(state='suggested', limit=50)

    state: CalendarMatchState = 'suggested'


class ReasonItem(LibraryResponse):
    """One served reason (a label and its value) for a match or a pick."""

    model_config = example(label='Photos inside the entry', value='92%')

    label: str
    value: str


class CalendarMatch(LibraryResponse):
    model_config = example(
        match_id=MATCH_ID,
        calendar_event=sample(CalendarEventRow),
        library_event=sample(EventCard),
        score=0.87,
        reasons=[sample(ReasonItem)],
    )

    match_id: str
    calendar_event: CalendarEventRow
    library_event: EventCard
    score: float
    reasons: list[ReasonItem]


class CalendarMatches(CountedPage):
    model_config = page_example(matches=[sample(CalendarMatch)])

    matches: list[CalendarMatch]


class CalendarMatchResult(LibraryResponse):
    """The answer of `POST {L}/calendar/matches/{match_id}/accept` and `/reject`."""

    model_config = example(state='accepted')

    state: CalendarMatchState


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


# --- memories ---------------------------------------------------------------------------


class MemoryCard(LibraryResponse):
    """One memory in a list."""

    model_config = example(
        memory_id=MEMORY_ID,
        kind='trip',
        title='Lisbon, June 2026',
        subtitle='5 days',
        cover_url=f'{_LIB}/photos/{IMAGE_ID}/thumbnail',
        period_start='2026-06-10',
        period_end='2026-06-14',
        photo_count=120,
        state='suggested',
        is_new=True,
        mood='warm',
    )

    memory_id: str
    kind: MemoryKind
    title: str
    subtitle: str | None
    cover_url: str
    period_start: str
    period_end: str
    photo_count: int
    state: MemoryState
    is_new: bool = Field(description='Not seen yet: the list route sets it as seen.')
    mood: Mood | None = Field(description='Picks the default music; null when none applies.')


class MemoryPhoto(PhotoTile):
    """A photo of a memory, with its place in it."""

    model_config = example(
        **sample(PhotoTile), role='cover', caption=None, reasons=[sample(ReasonItem)]
    )

    role: MemoryRole
    caption: str | None
    reasons: list[ReasonItem]


class MemoryChapter(LibraryResponse):
    model_config = example(idx=0, title='Arrival', caption=None, photos=[sample(MemoryPhoto)])

    idx: int
    title: str
    caption: str | None
    photos: list[MemoryPhoto]


class Memory(MemoryCard):
    """``GET {L}/memories/{memory_id}``."""

    model_config = example(
        **sample(MemoryCard),
        chapters=[sample(MemoryChapter)],
        title_source='template',
        reasons=[sample(ReasonItem)],
        meanings=[sample(EventMeaning) | {'share': None}],
        revision=4,
    )

    chapters: list[MemoryChapter]
    title_source: TitleSource
    reasons: list[ReasonItem]
    meanings: list[EventMeaning] = Field(
        max_length=MAX_DETAIL_MEANINGS,
        description='What its first 200 photos match, best score first; `[]` while meanings are off.',
    )
    revision: int = Field(description='Send as `expected_revision` with a change.')


class MemoriesQuery(PageQuery):
    model_config = example(state='suggested', kind='period', limit=50)

    state: MemoryState | None = None
    kind: MemoryKind | None = None


class Memories(CountedPage):
    model_config = page_example(memories=[sample(MemoryCard)])

    memories: list[MemoryCard]


class MemoryPatch(LibraryWire):
    """``PATCH {L}/memories/{memory_id}``: a stale `expected_revision` answers 409."""

    model_config = example(title='Summer in Lisbon', expected_revision=4)

    title: str | None = Field(default=None, min_length=1, max_length=200)
    subtitle: str | None = Field(default=None, max_length=200)
    state: MemoryState | None = None
    expected_revision: int = Field(ge=0)

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if not self.model_fields_set - {'expected_revision'}:
            raise ValueError('give a title, a subtitle or a state')
        return self


class MemoryPhotosRemoveRequest(LibraryWire):
    """``POST {L}/memories/{memory_id}/photos/remove``: answers the `Memory`."""

    model_config = example(image_ids=[IMAGE_ID])

    image_ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)


class MemoriesBuildRequest(LibraryWire):
    """``POST {L}/memories/build``: answers a ``JobRefWire``."""

    model_config = example(kinds=['period'])

    kinds: list[MemoryKind] | None = Field(default=None, description='All kinds when left out.')


class MemoryFromPromptRequest(LibraryWire):
    """``POST {L}/memories/from_prompt``: answers a ``JobRefWire``."""

    model_config = example(prompt='our hikes in autumn', length='standard')

    prompt: str = Field(min_length=1, max_length=500)
    length: PromptLength


# --- the slideshow timeline (`memory_timeline/1`) --------------------------------------


class TimelineMotion(LibraryWire):
    """Pan and zoom: a start and an end rectangle, `[x0, y0, x1, y1]`, normalised."""

    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={
            'examples': [{'from': [0.0, 0.05, 1.0, 0.95], 'to': [0.08, 0.1, 0.92, 0.9]}]
        },
    )

    from_: _RECT = Field(alias='from')
    to: _RECT

    @model_validator(mode='after')
    def _inside_the_frame(self) -> Self:
        for x0, y0, x1, y1 in (self.from_, self.to):
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError(
                    'a rectangle is [x0, y0, x1, y1] with 0 <= x0 < x1 <= 1, same for y'
                )
        return self


class TimelineMusic(LibraryWire):
    model_config = example(
        track_id=TRACK_ID, start_s=0.0, gain_db=-3.0, fade_in_s=1.0, fade_out_s=2.5
    )

    track_id: str
    start_s: float = Field(ge=0)
    gain_db: float
    fade_in_s: float = Field(ge=0)
    fade_out_s: float = Field(ge=0)


class TimelineTitleCard(LibraryWire):
    model_config = example(title='Lisbon, June 2026', subtitle='5 days', duration_s=3.0)

    title: str
    subtitle: str | None
    duration_s: float = Field(gt=0)


class TimelineEndCard(LibraryWire):
    model_config = example(lines=['Music: Dawn by A. Artist, CC0'], duration_s=3.0)

    lines: list[str] = Field(max_length=10)
    duration_s: float = Field(gt=0)


class TimelineShot(LibraryWire):
    model_config = example(
        image_id=IMAGE_ID,
        start_s=3.0,
        duration_s=2.4,
        transition='dissolve',
        transition_s=0.5,
        motion=TimelineMotion.model_config['json_schema_extra']['examples'][0],  # type: ignore[index]
        chapter_title=None,
        caption=None,
    )

    image_id: str
    start_s: float = Field(ge=0)
    duration_s: float = Field(gt=0)
    transition: Transition
    transition_s: float = Field(ge=0)
    motion: TimelineMotion
    chapter_title: str | None
    caption: str | None


class TimelineDocument(LibraryWire):
    """The stored edit: title card, shots, end card, music, preset."""

    model_config = example(
        version=1,
        preset='landscape_1080p',
        fps=30,
        music=sample(TimelineMusic),
        title_card=sample(TimelineTitleCard),
        items=[sample(TimelineShot)],
        end_card=sample(TimelineEndCard),
    )

    version: Literal[1]
    preset: RenderPreset
    fps: int = Field(ge=1, le=120)
    music: TimelineMusic | None
    title_card: TimelineTitleCard | None
    items: list[TimelineShot] = Field(max_length=MAX_TIMELINE_SHOTS)
    end_card: TimelineEndCard | None


class MemoryTimeline(LibraryResponse):
    """``GET {L}/memories/{memory_id}/timeline`` (and the answer of the `PUT`)."""

    model_config = example(
        timeline=sample(TimelineDocument),
        beats=[0.0, 0.5, 1.0, 1.5],
        preview_urls={IMAGE_ID: f'{_LIB}/photos/{IMAGE_ID}/preview'},
        revision=2,
    )

    timeline: TimelineDocument = Field(
        description='Shots of photos no longer eligible are left out when served.'
    )
    beats: list[float] = Field(description='Beat times of the chosen track, in seconds.')
    preview_urls: dict[str, str] = Field(description='A served preview per `image_id`.')
    revision: int


class MemoryTimelineWrite(LibraryWire):
    """``PUT {L}/memories/{memory_id}/timeline``: 409 on a stale revision, 422 on a photo that is
    no longer eligible."""

    model_config = example(timeline=sample(TimelineDocument), expected_revision=2)

    timeline: TimelineDocument
    expected_revision: int = Field(ge=0)


# --- featured photos -----------------------------------------------------------------------


class FeaturedPhoto(PhotoTile):
    model_config = example(**sample(PhotoTile), years_ago=3)

    years_ago: int


class Featured(LibraryResponse):
    """``GET {L}/featured``: today's photos from earlier years."""

    model_config = example(photos=[sample(FeaturedPhoto)])

    photos: list[FeaturedPhoto]


# --- music and renders ------------------------------------------------------------------


class MusicTrack(LibraryResponse):
    """A music track (not a GPS `Track`)."""

    model_config = example(
        track_id=TRACK_ID,
        title='Dawn',
        artist='A. Artist',
        licence='CC0',
        duration_s=142.0,
        bpm=96.0,
        analysed=True,
        mood='calm',
    )

    track_id: str
    title: str
    artist: str
    licence: str
    duration_s: float
    bpm: float | None
    analysed: bool
    mood: Mood | None


class MusicTracks(LibraryResponse):
    model_config = example(tracks=[sample(MusicTrack)])

    tracks: list[MusicTrack]


class MusicTrackUpload(LibraryWire):
    """The form fields of `POST {L}/music` (the audio file is the multipart part)."""

    model_config = example(
        title='Dawn',
        artist='A. Artist',
        licence='CC0',
        licence_url='https://creativecommons.org/publicdomain/zero/1.0/',
        attribution=None,
        mood='calm',
    )

    title: str = Field(min_length=1, max_length=200)
    artist: str = Field(min_length=1, max_length=200)
    licence: str = Field(min_length=1, max_length=100)
    licence_url: str = Field(min_length=1, max_length=2_000)
    attribution: str | None = Field(default=None, max_length=500)
    mood: Mood | None = None


class MusicSuggested(LibraryResponse):
    """``GET {L}/memories/{memory_id}/music/suggested``."""

    model_config = example(track=sample(MusicTrack))

    track: MusicTrack | None = Field(description='Null when the library has no track.')


class RenderRequest(LibraryWire):
    """``POST {L}/memories/{memory_id}/renders``."""

    model_config = example(preset='landscape_1080p', length='standard')

    preset: RenderPreset
    length: PromptLength | None = None


class RenderStarted(LibraryResponse):
    model_config = example(render_id=RENDER_ID, job_id=JOB_ID)

    render_id: str
    job_id: str


class Render(LibraryResponse):
    """``GET {L}/renders/{render_id}``."""

    model_config = example(
        render_id=RENDER_ID,
        status='done',
        duration_s=62.0,
        size_bytes=48_000_000,
        file_url=f'{_LIB}/renders/{RENDER_ID}/file',
        created_at='2026-11-24T09:00:00Z',
    )

    render_id: str
    status: RenderStatus = Field(description='`stale`: a photo is no longer eligible.')
    duration_s: float | None
    size_bytes: int | None
    file_url: str | None = Field(description='Null until `done`, and when `stale`.')
    created_at: str


class RenderStaleDetail(LibraryResponse):
    """The `detail` of `410 render_stale` on the render file route."""

    model_config = example(
        error='render_stale', message='A photo of this render is no longer eligible.'
    )

    error: Literal['render_stale']
    message: str


# --- things (meanings): the pages ------------------------------------------------------------


class MeaningGroup(LibraryResponse):
    model_config = example(group='theme', label='Themes')

    group: str = Field(description='The `group` of the items that sit under this heading.')
    label: str = Field(description="The heading in the library's language.")


class MeaningItem(LibraryResponse):
    model_config = example(
        meaning_id=MEANING_ID,
        name='beach',
        label='Beach',
        kind='theme',
        group='theme',
        count=420,
        count_capped=False,
    )

    meaning_id: str
    name: str
    label: str
    kind: MeaningKind
    group: str
    count: int
    count_capped: bool = Field(description='More than `count`; the count stops at 10,000.')


class MeaningsQuery(PageQuery):
    model_config = example(kind=['theme', 'setting'], limit=50)

    kind: list[MeaningKind] | None = Field(
        default=None, description='`theme` and `setting` when left out.'
    )


class MeaningPage(LibraryResponse):
    model_config = example(
        items=[sample(MeaningItem)], groups=[sample(MeaningGroup)], next_cursor=None
    )

    items: list[MeaningItem]
    groups: list[MeaningGroup]
    next_cursor: str | None


class MeaningStatus(LibraryResponse):
    model_config = example(
        state='on',
        reason='Meanings are measured for this library`s encoder.',
        model='pe_core_l14_336@1',
        n_meanings=96,
        n_not_measured=4,
        last_run_at='2026-11-24T01:30:00Z',
    )

    state: MeaningsState
    reason: str = Field(description='A served sentence; says why meanings are off.')
    model: str | None = Field(description='`key@version` of the encoder; null while off.')
    n_meanings: int
    n_not_measured: int
    last_run_at: str | None


class PhotoMeaningsQuery(LibraryWire):
    """``GET {L}/photos/{photo_id}/meanings``."""

    model_config = example(kind=['theme'])

    kind: list[MeaningKind] | None = Field(default=None, description='Every kind when left out.')


class PhotoMeanings(LibraryResponse):
    model_config = example(meanings=[sample(PhotoMeaning)])

    meanings: list[PhotoMeaning]


class MeaningPhotosQuery(PageQuery):
    """``GET {L}/meanings/{meaning_id}/photos``: answers `TimelinePhotos` with `bucket=''`."""

    model_config = example(limit=100)


class MeaningsBuildRequest(LibraryWire):
    """``POST {L}/meanings/build``: answers a ``JobRefWire``."""

    model_config = example(photo_ids=[IMAGE_ID])

    photo_ids: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_BUILD_PHOTOS,
        description='All photos when left out.',
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
