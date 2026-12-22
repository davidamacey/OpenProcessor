"""Wire models of the gallery's "create" phase: events, library settings, memories, featured photos,
music, renders, and things (meanings). The calendar and the holidays are in ``library_calendar``; a
memory's slideshow timeline is in ``library_timeline``.

Spec: ``30_p2c_create.md`` section 7, with chapter 5's ``INTERFACE.md`` winning where they differ
(sections 7, 8, 12 and 13): ids are wire ids, never integer keys; a memory carries a ``mood`` and
the kind ``period``; the detail answers of an event and of a memory carry ``meanings``; no answer
holds a secret or a token. A job route answers ``JobRefWire`` (``config_common``); the base classes
and example helpers come from ``library_organise`` (one copy).

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from src.domain.graph_served import ABOUT_MAX, AboutKind
from src.schemas.curation.library_moment import MomentTile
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
    TitledPageQuery,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.privacy_display import PictureRedaction


EventKind = Literal['event', 'trip']
CalendarMatchState = Literal['suggested', 'accepted', 'rejected']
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
    'rediscover',
    'tradition',
    'group',
    'last_seen',
]
MemoryState = Literal['suggested', 'saved', 'dismissed']
MemoryLifecycleStage = Literal['draft', 'ready']
TitleDraftState = Literal['offered', 'used', 'dismissed']
TitleSource = Literal['calendar', 'holiday', 'birthday', 'vlm', 'template', 'user']
Mood = Literal['calm', 'warm', 'upbeat']
MemoryRole = Literal['cover', 'key', 'member']
PromptLength = Literal['short', 'standard', 'long']
RenderPreset = Literal['landscape_1080p', 'portrait_1080p', 'square_1080p']
RenderStatus = Literal['queued', 'running', 'done', 'failed', 'stale']
RenderEncoder = Literal['hardware', 'cpu']
VlmTitles = Literal['off', 'hosted_text_only']
QuestionsSetting = Literal['off', 'local', 'hosted_text_only']
SearchTranslation = QuestionsSetting
MeaningKind = Literal['theme', 'event_kind', 'utility', 'setting']
MeaningsState = Literal['on', 'off']
RebuildScope = Literal['incremental', 'full']

NOTE_MAX = 2_000
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NOTE_MAX)]
MAX_DETAIL_MEANINGS = 10
MAX_BUILD_PHOTOS = 1_000

EVENT_ID = '7b0c1e9a-2f4d-4a55-8d1c-3e6f9a0b1c21'
MEMORY_ID = '2c9d5e71-8a3b-4f06-b4d2-6a1e0c7f9b32'
MEANING_ID = '4e8a6c13-5d27-4b9e-a0f1-7c3d2b8e5a43'
TRACK_ID = 'd6f8b0c2-4e5a-4f91-9c3d-5e7a9b1c3d98'
RENDER_ID = 'e7a9c1d3-5f6b-4a02-8d4e-6f8b0c2d4ea9'
JOB_ID = 'f8b0d2e4-6a7c-4b13-9e5f-7a9c1d3e5fba'
DEFAULT_TREE_TEMPLATE = '{yyyy}/{yyyy}-{MM}-{dd}/{filename}'
_LIB = '/curation/projects/holiday/library'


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
    model_config = example(
        match_id='0192f3a4-7b1c-7d2e-9a40-5c8e1f2b3a64',
        calendar_event_id='c5e7a9b1-3d4f-4e80-8b2c-4d6f8a0b2c87',
        summary='Anna`s birthday',
        state='accepted',
    )

    match_id: str = Field(description='The match; what Accept and Reject are asked for.')
    calendar_event_id: str = Field(description='The entry; what "Make an album" is asked for.')
    summary: str = Field(description='Masked for a private entry.')
    state: CalendarMatchState


class EventCard(PictureRedaction):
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
        redact=[],
        redact_pending=False,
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
        **sample(EventCard),
        chapters=[sample(EventChapter)],
        meanings=[sample(EventMeaning)],
        note=None,
        note_suggestion=None,
        revision=2,
    )

    chapters: list[EventChapter]
    meanings: list[EventMeaning] = Field(
        max_length=MAX_DETAIL_MEANINGS, description='Best score first; `[]` while meanings are off.'
    )
    note: str | None = Field(default=None, description="The person's note; null when none.")
    note_suggestion: str | None = Field(
        default=None,
        description="The entry's description, only with `calendar_store_descriptions` on, a "
        'public entry and no note yet.',
    )
    revision: int = Field(default=0, ge=0, description='Send as `expected_revision` with a change.')


class EventsQuery(LibraryFilter, PageQuery):
    model_config = example(kind='trip', limit=50)

    kind: EventKind | None = Field(default=None, description='Events and trips when left out.')
    notable: bool = Field(
        default=True,
        description='Only the events and trips that stand out (an outing, a trip, a stay, a busy day, '
        'a rare place, named people) and hold at least `minimums.event_moments` photos of the memories profile; '
        '`false` lists every event, the routine days too.',
    )


class EventPhotosQuery(PageQuery):
    """``GET {L}/events/{event_id}/photos``: answers `TimelinePhotos` with `bucket=''`."""

    model_config = example(limit=100)


class Events(CountedPage):
    model_config = page_example(events=[sample(EventCard)])

    events: list[EventCard]


class EventsRebuildRequest(LibraryWire):
    """``POST {L}/events/rebuild``: answers a ``JobRefWire``."""

    model_config = example(scope='incremental')

    scope: RebuildScope


# --- library settings -----------------------------------------------------------------


PlateTextMode = Literal['off', 'raw']
PlateTextUnavailableReason = Literal[
    'model_not_built',
    'model_turned_off',
    'footprint_off',
    'gpu_too_small',
    'tier_off',
    'ceiling_off',
]


class LibrarySettings(LibraryResponse):
    """``GET {L}/settings``."""

    model_config = example(
        language='en',
        language_options=['en'],
        home_place=None,
        home_inferred=sample(PlaceRef),
        home_inferred_since=dt.date(2020, 2, 1).isoformat(),
        holiday_country='PT',
        holiday_subdivision=None,
        memories_enabled=True,
        vlm_titles='off',
        questions='off',
        search_languages=['es', 'fr', 'de', 'pt', 'zh'],
        search_language_options=['de', 'es', 'fr', 'pt', 'zh'],
        search_translation='local',
        lookup_available=False,
        calendar_store_descriptions=False,
        hide_low_quality=False,
        body_link=False,
        time_zone='Europe/Lisbon',
        time_zone_options=['Europe/Lisbon', 'UTC'],
        faces_enabled=True,
        faces_available=True,
        quarantine=False,
        quarantine_days=30,
        face_regions_import=False,
        face_regions_export=False,
        storage_tree=False,
        storage_tree_template=DEFAULT_TREE_TEMPLATE,
        health_check_minutes=60,
        health_check_share=0.05,
        video_transcript=False,
        machine_captions=True,
        plate_text_mode='raw',
        plate_text_available=True,
        plate_text_unavailable_reason=None,
        plate_text_reader='pair',
        revision=3,
    )

    language: str = Field(description='A code of `language_options`.')
    language_options: list[str] = Field(
        description='The language codes of the title files this build ships; read only.'
    )
    home_place: PlaceRef | None
    home_inferred: PlaceRef | None = Field(
        description="The place the graph infers home is, valid on the library's day; read only, set only by "
        'the person (`PATCH` of `home_place`). Null when the photos give none or a position policy '
        'keeps no position.'
    )
    home_inferred_since: dt.date | None = Field(
        description='The first day a photo was taken at the inferred home; null with `home_inferred`.'
    )
    holiday_country: str | None = Field(description='ISO 3166-1 alpha-2.')
    holiday_subdivision: str | None
    memories_enabled: bool
    vlm_titles: VlmTitles
    questions: QuestionsSetting = Field(
        default='off',
        description='Whether the search takes typed questions (`POST .../library/search/ask`): `off`, or '
        '`local` and `hosted_text_only`, which both turn them on and read them the same way: by rules '
        'against what the library holds. No question is sent to a model, whichever value is set.',
    )
    search_languages: list[str] = Field(
        default_factory=list,
        description='The languages search understands besides English: codes of `search_language_options`.',
    )
    search_language_options: list[str] = Field(
        default_factory=list,
        description='The language codes with a words file other than English; read only.',
    )
    search_translation: SearchTranslation = Field(
        default='local',
        description='What may translate the words a search leaves after its chips: `off`; `local`: the '
        'words are translated by the model on this computer; a name, place or date the search '
        'recognized is not sent; `hosted_text_only`: the same words may also go to a model elsewhere, as '
        'text; a name, place or date the search recognized is not sent; words it did not recognize are '
        'sent as typed.',
    )
    lookup_available: bool = Field(
        default=False,
        description='Whether the active vision model runs on this host, so "What is this?" may send it a '
        'picture; read only.',
    )
    calendar_store_descriptions: bool
    hide_low_quality: bool
    body_link: bool
    time_zone: str | None = Field(
        default=None, description='An IANA name; null means UTC. Decides when a day starts.'
    )
    time_zone_options: list[str] = Field(
        default_factory=list, description='The names `time_zone` accepts; read only.'
    )
    faces_enabled: bool = Field(
        default=True,
        description='Face detection and recognition for this library; effective only while the '
        'deployment switch is on.',
    )
    faces_available: bool = Field(
        default=True,
        description='Whether the deployment runs face recognition at all (`OP_FACES_ENABLED`); read only. '
        'While false, `faces_enabled` has no effect and the people screens say so.',
    )
    quarantine: bool = Field(
        default=False,
        description='Emptying the trash moves a folder original aside instead of leaving it.',
    )
    quarantine_days: int = Field(
        default=30, ge=1, description='Days before a quarantined file is "ready to delete by you".'
    )
    face_regions_import: bool = Field(
        default=False, description='Read named face regions from files at ingest.'
    )
    face_regions_export: bool = Field(
        default=False, description='Write named face regions into exported sidecars.'
    )
    storage_tree: bool = Field(
        default=False, description='Keep a readable tree of hard links to uploaded originals.'
    )
    storage_tree_template: str = Field(
        default=DEFAULT_TREE_TEMPLATE, max_length=200, description="The tree's layout."
    )
    health_check_minutes: int = Field(
        default=60, ge=1, description="The nightly checksum check's time limit."
    )
    health_check_share: float = Field(
        default=0.05, gt=0, le=1, description='The share of photos checked per night.'
    )
    video_transcript: bool = Field(
        default=False,
        description="Send the speech of this library's videos to OpenTranscribe for a transcript.",
    )
    machine_captions: bool = Field(
        default=True,
        description='A short caption of each photo, written in the background by the vision model of this '
        'computer (only while that model runs on this host, and never for a hidden or locked photo). The '
        'photo keeps its own caption apart. Off stops the job and hides the written captions in the photo '
        'detail and in search; they come back when it is turned on.',
    )
    plate_text_mode: PlateTextMode = Field(
        description='The plate reading mode in force: `raw` reads and stores the text of plates, `off` '
        "reads none (the lower of the library's own choice and the deployment ceiling). It is changed "
        'with `PUT {P}/privacy`, never here; read only.'
    )
    plate_text_available: bool = Field(
        description='Whether plates can be read here: the plate detector is installed and on, and the '
        'deployment ceiling allows it; read only. While false the setting cannot be turned on '
        '(409 `plate_text_unavailable`).'
    )
    plate_text_unavailable_reason: PlateTextUnavailableReason | None = Field(
        description='Why `plate_text_available` is false; null when it is true.'
    )
    plate_text_reader: Literal['pair', 'ocr_only'] = Field(
        description='`pair`: two readers check each other. `ocr_only`: the plate reader is not '
        'installed, so PP-OCR reads alone and the screen says so.'
    )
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
    questions: QuestionsSetting | None = None
    search_languages: list[str] | None = Field(
        default=None,
        max_length=16,
        description='Codes of `search_language_options`; an empty list turns every other language off.',
    )
    search_translation: SearchTranslation | None = None
    calendar_store_descriptions: bool | None = None
    hide_low_quality: bool | None = None
    body_link: bool | None = None
    time_zone: str | None = Field(
        default=None, max_length=64, description='An IANA name; null clears it (UTC).'
    )
    faces_enabled: bool | None = None
    quarantine: bool | None = None
    quarantine_days: int | None = Field(default=None, ge=1)
    face_regions_import: bool | None = None
    face_regions_export: bool | None = None
    storage_tree: bool | None = None
    storage_tree_template: str | None = Field(default=None, min_length=1, max_length=200)
    health_check_minutes: int | None = Field(default=None, ge=1)
    health_check_share: float | None = Field(default=None, gt=0, le=1)
    video_transcript: bool | None = None
    machine_captions: bool | None = None
    expected_revision: int = Field(ge=0)

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if not self.model_fields_set - {'expected_revision'}:
            raise ValueError('give at least one setting to change')
        return self


class ReasonItem(LibraryResponse):
    """One served reason (a label and its value) for a match or a pick."""

    model_config = example(label='Photos inside the entry', value='92%')

    label: str
    value: str


# --- memories ---------------------------------------------------------------------------


class MemoryCard(PictureRedaction):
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
        stage='ready',
        n_new_photos=0,
        recurring=False,
        title_is_date=False,
        surfaced=None,
        redact=[],
        redact_pending=False,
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
    stage: MemoryLifecycleStage = Field(
        default='ready', description='`draft` while the period is still collecting photos.'
    )
    n_new_photos: int = Field(
        default=0, ge=0, description='Photos of a saved memory that arrived since it was built.'
    )
    recurring: bool = Field(
        default=False,
        description='The period is a week or day that recurs across years (on this day, traditions): show it without a year.',
    )
    title_is_date: bool = Field(
        default=False,
        description='The title already names the period (its year), so the screen prints the count without the dates again.',
    )
    surfaced: ReasonItem | None = Field(
        default=None, description='Why it is shown today; null when it is not.'
    )


class FactItem(LibraryResponse):
    """One fact of a period memory: a served label and a value (a number or ISO date is formatted
    by the screen); a person or place carries its wire id so the screen can link."""

    model_config = example(
        key='facts.people',
        label='Most photographed',
        value='Ana',
        count=41,
        ref_kind='person',
        ref_id='5d0b8a0e-1c0e-4f7e-8d3a-0a4c9a2b7e11',
    )

    key: str = Field(description='The label key in the title file, `facts.<name>`.')
    label: str
    value: str | int
    count: int | None = Field(ge=0, description='The photos behind a person or place fact.')
    ref_kind: Literal['person', 'place'] | None
    ref_id: str | None


class MemoryKindCount(LibraryResponse):
    """One kind of the memories list with its served label and how many the person has."""

    model_config = example(kind='trip', label='Trips', count=12)

    kind: MemoryKind
    label: str
    count: int = Field(ge=0)


class MemoryPhoto(MomentTile):
    """A photo of a memory, with its place in it; a video carries its highlight as the moment."""

    model_config = example(
        **sample(MomentTile), role='cover', caption=None, reasons=[sample(ReasonItem)]
    )

    role: MemoryRole
    caption: str | None
    reasons: list[ReasonItem]


class MemoryAboutFact(LibraryResponse):
    """One thing a memory is about: a person, a group, an event or a trip, a holiday or a place."""

    model_config = example(
        kind='place',
        id='1a9e3c44-7d0b-4c43-8b0e-6f2f0d3b5c22',
        label='Lisbon',
        place='locality:2267057',
    )

    kind: AboutKind
    id: str = Field(description='The wire id of the person, group, event, trip, holiday or place.')
    label: str = Field(
        description='The name to show: a person by name, a group by its named members.'
    )
    place: str | None = Field(
        default=None,
        description='The key of a place the library lists (`locality:<id>`, `admin1:..`, `country:..`), the '
        'value the `place` filter takes; null for any other subject and for a frequent place.',
    )


class MemoryChapter(LibraryResponse):
    model_config = example(idx=0, title='Arrival', caption=None, photos=[sample(MemoryPhoto)])

    idx: int
    title: str
    caption: str | None
    photos: list[MemoryPhoto]


class TitleDraftView(LibraryResponse):
    """A title a phone drafted: a suggestion that becomes the title only when the person uses it."""

    model_config = example(text='Five days in Lisbon', device="Anna's iPhone", state='offered')

    text: str
    device: str | None = Field(
        description='The phone that drafted it; null when that phone is gone.'
    )
    state: TitleDraftState


class Memory(MemoryCard):
    """``GET {L}/memories/{memory_id}``."""

    model_config = example(
        **sample(MemoryCard),
        chapters=[sample(MemoryChapter)],
        title_source='template',
        reasons=[sample(ReasonItem)],
        meanings=[sample(EventMeaning) | {'share': None}],
        revision=4,
        note=None,
        facts=[],
        n_added=0,
        score_terms={'size': 2.7, 'people': 1.1, 'quality': 0.6},
        title_draft=None,
        about=[sample(MemoryAboutFact)],
        why=['Made from the photos of one person over the years.'],
    )

    chapters: list[MemoryChapter]
    title_source: TitleSource
    reasons: list[ReasonItem]
    meanings: list[EventMeaning] = Field(
        max_length=MAX_DETAIL_MEANINGS,
        description='What its first 200 photos match, best score first; `[]` while meanings are off.',
    )
    revision: int = Field(description='Send as `expected_revision` with a change.')
    note: str | None = Field(default=None, description="The person's note; null when none.")
    facts: list[FactItem] = Field(
        default_factory=list, description='What the period holds; `[]` for any other kind.'
    )
    n_added: int = Field(default=0, ge=0, description='Photos the person added by hand.')
    score_terms: dict[str, float] | None = Field(
        default=None,
        description='The named terms of the memory`s score as the build stored them (numbers only); '
        'null for a memory built before the terms were stored.',
    )
    title_draft: TitleDraftView | None = Field(
        default=None, description='The draft a phone offered for the title; null when none is live.'
    )
    about: list[MemoryAboutFact] = Field(
        default_factory=list,
        max_length=ABOUT_MAX,
        description='What the memory is about, strongest first; a subject with no name is left out. '
        '`[]` for a memory built before the graph.',
    )
    why: list[str] = Field(
        default_factory=list,
        description='Why the memory exists, as sentences: what it is made from, then one for each '
        'thing the graph found that made it stand out.',
    )


class MemoriesQuery(TitledPageQuery):
    model_config = example(state='suggested', kind='period', stage='ready', limit=50)

    state: MemoryState | None = None
    kind: MemoryKind | None = None
    stage: MemoryLifecycleStage | None = Field(
        default=None, description='Left out means `ready`; `draft` lists what still collects.'
    )
    mark_seen: bool = Field(
        default=True,
        description='Whether the memories of the page are marked seen. A screen that only fills a '
        'chooser sends `false`, so a memory nobody looked at keeps its `is_new` mark.',
    )


class Memories(CountedPage):
    model_config = page_example(memories=[sample(MemoryCard)], kinds=[sample(MemoryKindCount)])

    memories: list[MemoryCard]
    kinds: list[MemoryKindCount] = Field(
        default_factory=list, description='Every kind the person has, with its count.'
    )


class MemoryPatch(LibraryWire):
    """``PATCH {L}/memories/{memory_id}``: a stale `expected_revision` answers 409."""

    model_config = example(title='Summer in Lisbon', expected_revision=4)

    title: str | None = Field(default=None, min_length=1, max_length=200)
    subtitle: str | None = Field(default=None, max_length=200)
    state: MemoryState | None = None
    note: Note | None = Field(default=None, description='1 to 2,000 characters, or null to clear.')
    expected_revision: int = Field(ge=0)

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if not self.model_fields_set - {'expected_revision'}:
            raise ValueError('give a title, a subtitle, a state or a note')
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
        analysis_off=None,
    )

    track_id: str
    title: str
    artist: str
    licence: str
    duration_s: float
    bpm: float | None
    analysed: bool
    mood: Mood | None
    analysis_off: str | None = Field(
        description='Why a track that is not analyzed will not be: slideshow videos are off on this '
        'server. Null for an analyzed track and while the analysis can run.'
    )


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

    @model_validator(mode='before')
    @classmethod
    def _the_file_part_is_not_a_form_field(cls, data: object) -> object:
        """FastAPI validates a form model against every part of the request, the file included, so the
        ``extra='forbid'`` of this model refused every upload (422 ``extra_forbidden`` on ``file``).
        The file is its own parameter of the route; any other unknown field is still refused."""
        if isinstance(data, dict) and 'file' in data:
            return {name: value for name, value in data.items() if name != 'file'}
        return data


class MusicSuggested(LibraryResponse):
    """``GET {L}/memories/{memory_id}/music/suggested``."""

    model_config = example(track=sample(MusicTrack))

    track: MusicTrack | None = Field(
        description='Null when the library has no analyzed track yet (the starter tracks are fetched and '
        'analyzed on first use).'
    )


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
        encoder='cpu',
        created_at='2026-11-24T09:00:00Z',
    )

    render_id: str
    status: RenderStatus = Field(description='`stale`: a photo is no longer eligible.')
    duration_s: float | None
    size_bytes: int | None
    file_url: str | None = Field(description='Null until `done`, and when `stale`.')
    encoder: RenderEncoder | None = Field(
        description='The encoder that ran: `hardware` (NVENC) or `cpu` (libx264). Null until the job starts.'
    )
    created_at: str


class MemoryRender(Render):
    """One render in ``GET {L}/memories/{memory_id}/renders``."""

    model_config = example(**sample(Render), preset='landscape_1080p', job_id=JOB_ID)

    preset: RenderPreset
    job_id: str | None = Field(description='The job that made it; null once the job is gone.')


class MemoryRenders(LibraryResponse):
    """``GET {L}/memories/{memory_id}/renders``."""

    model_config = example(renders=[sample(MemoryRender)])

    renders: list[MemoryRender] = Field(description='Newest first, at most 20.')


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


class MeaningItem(PictureRedaction):
    model_config = example(
        meaning_id=MEANING_ID,
        name='beach',
        label='Beach',
        kind='theme',
        group='theme',
        count=420,
        count_capped=False,
        threshold='measured',
        cover_url=f'{_LIB}/photos/{IMAGE_ID}/thumbnail',
        redact=[],
        redact_pending=False,
    )

    meaning_id: str
    name: str
    label: str
    kind: MeaningKind
    group: str
    count: int
    count_capped: bool = Field(description='More than `count`; the count stops at 10,000.')
    threshold: Literal['measured', 'phrase_floor'] = Field(
        description="`measured`: the thing's own threshold for the library's image model was used; "
        "`phrase_floor`: it has none and the encoder's general limit was used."
    )
    cover_url: str | None = Field(
        description='The thumbnail of the photo that matches the thing best, among the photos a '
        'person can see; null when none is visible.'
    )


class MeaningsQuery(PageQuery):
    model_config = example(kind=['theme', 'setting'], limit=50)

    kind: list[MeaningKind] | None = Field(
        default=None, description='`theme`, `setting` and `utility` when left out.'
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
        reason="Things are measured for this library's image model.",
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
