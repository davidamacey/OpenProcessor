"""Wire models of chapter 8: the today card, calendar albums, notes, birth dates, the view beacon
and the ranking that learns.

Spec: chapter 8's ``INTERFACE.md`` sections 5 to 9. Ids are wire ids, never integer keys; a served
sentence is a ``str`` in the library's language; a count is an ``int`` with ``ge=0``. Three leaf
models live beside the models that hold them, because this module imports those modules and a
second import the other way would be a cycle: ``FactItem`` and ``MemoryKindCount`` in
``library_create``, ``SourceTrust`` and the two calendar album literals in ``library_calendar``.
The base classes and example helpers come from ``library_organise`` (one copy).

Pydantic v2 models, one example each (``json_schema_extra``), exported to
``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal, Self

from pydantic import Field, model_validator

from src.schemas.curation.library_calendar import (
    CALENDAR_EVENT_ID,
    CalendarAlbumMode,
    CalendarAlbumState,
    CalendarEventRow,
)
from src.schemas.curation.library_create import EVENT_ID, MEMORY_ID, FeaturedPhoto, MemoryCard, Note
from src.schemas.curation.library_metadata import OP_ID
from src.schemas.curation.library_organise import (
    IMAGE_ID,
    MAX_PAGE,
    PERSON_ID,
    CountedPage,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    PhotoTile,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.library_rules import SmartAlbum
from src.schemas.curation.privacy_display import PictureRedaction


SurfacedReason = Literal[
    'new', 'anniversary', 'occasion', 'rediscover', 'tradition', 'year_in_review'
]
CollectionKind = Literal['event', 'trip', 'album', 'memory']
RankingState = Literal['not_enough', 'no_gain', 'offered', 'on', 'off']
RankingSwitch = Literal['on', 'off']

MAX_TODAY_MEMORIES = 20
MAX_TODAY_ALBUMS = 2
MAX_ALBUM_PHOTOS_PER_CALL = 500
MAX_MEMORY_ADD = 200
MAX_VIEWED = 200
EXAMPLE_DAY = dt.date(2026, 11, 27)
SMART_ALBUM_ID = '7c1c2b8e-0f6a-4b9f-a7f5-3b3a9d6b0f21'

_MAX_DAYS = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
_LIB = '/curation/projects/holiday/library'


# --- today ----------------------------------------------------------------------------


class TodayMemory(LibraryResponse):
    """One pick of the day: the memory card and why it is shown."""

    model_config = example(
        memory=sample(MemoryCard),
        reason_kind='anniversary',
        reason='5 years ago this week',
        years=5,
    )

    memory: MemoryCard
    reason_kind: SurfacedReason
    reason: str = Field(description="The served sentence, in the library's language.")
    years: int | None = Field(
        ge=1, description='The years back for an anniversary or a year in review; else null.'
    )


class TodayBirthday(LibraryResponse):
    """A named, visible person whose birthday is today."""

    model_config = example(
        person_id=PERSON_ID,
        name='Ana',
        turns=7,
        label='Ana turns 7',
    )

    person_id: str
    name: str
    turns: int | None = Field(ge=0, description='The age reached today; null without a birth year.')
    label: str = Field(description='The served sentence.')


class CalendarAlbumCard(PictureRedaction):
    """The album of a calendar entry, as a suggestion or a saved one."""

    model_config = example(
        smart_album_id=SMART_ALBUM_ID,
        title='Lisbon weekend',
        state='suggested',
        mode='sync',
        calendar_event=sample(CalendarEventRow),
        photo_count=64,
        photo_count_capped=False,
        count_unknown=False,
        cover_url=f'{_LIB}/photos/{IMAGE_ID}/thumbnail',
        redact=[],
        redact_pending=False,
    )

    smart_album_id: str
    title: str
    state: CalendarAlbumState
    mode: CalendarAlbumMode
    calendar_event: CalendarEventRow | None = Field(
        description='The entry the album follows; null once the entry is gone.'
    )
    photo_count: int = Field(
        ge=0, description="The photos in the entry's window by the album's test."
    )
    photo_count_capped: bool = Field(description='The album has more photos than `photo_count`.')
    count_unknown: bool = Field(
        description='The count did not finish in time: `photo_count` is then 0 and means nothing.'
    )
    cover_url: str | None


class CalendarAlbums(CountedPage):
    """``GET {L}/calendar/albums``."""

    model_config = example(
        albums=[sample(CalendarAlbumCard)],
        next_cursor=None,
        total=1,
        total_capped=False,
        total_unknown=False,
    )

    albums: list[CalendarAlbumCard]


class Today(LibraryResponse):
    """``GET {L}/today``: the person's day. Every part is checked against the rules when read."""

    model_config = example(
        day=EXAMPLE_DAY.isoformat(),
        memories=[sample(TodayMemory)],
        featured=[sample(FeaturedPhoto)],
        birthdays=[sample(TodayBirthday)],
        album_suggestions=[sample(CalendarAlbumCard)],
        collecting=None,
    )

    day: dt.date = Field(description="The library's day (its time zone), not the server's.")
    memories: list[TodayMemory] = Field(max_length=MAX_TODAY_MEMORIES)
    featured: list[FeaturedPhoto] = Field(
        description='Photos from earlier years, a new set each day.'
    )
    birthdays: list[TodayBirthday]
    album_suggestions: list[CalendarAlbumCard] = Field(max_length=MAX_TODAY_ALBUMS)
    collecting: MemoryCard | None = Field(description='The newest draft: "still collecting".')


# --- calendar albums: requests -----------------------------------------------------------


class CalendarAlbumCreate(LibraryWire):
    """``POST {L}/calendar/albums``: a second call for the same entry answers the album that exists."""

    model_config = example(calendar_event_id=CALENDAR_EVENT_ID, mode='sync')

    calendar_event_id: str
    mode: CalendarAlbumMode


class SmartAlbumPhotosRequest(LibraryWire):
    """``POST {L}/smart_albums/{smart_album_id}/photos`` and ``.../photos/remove``."""

    model_config = example(image_ids=[IMAGE_ID])

    image_ids: list[str] = Field(min_length=1, max_length=MAX_ALBUM_PHOTOS_PER_CALL)


class SmartAlbumTakeOut(LibraryResponse):
    """``POST {L}/smart_albums/{smart_album_id}/photos/remove``: the album as it is now and the operation that
    undoes the take-out."""

    model_config = example(album=sample(SmartAlbum), n_photos=3, op_id=OP_ID)

    album: SmartAlbum
    n_photos: int = Field(
        ge=0, description='Photos taken out by this call; one already out is not counted.'
    )
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null when no photo changed.'
    )


class SmartAlbumModePatch(LibraryWire):
    """``PATCH {L}/smart_albums/{smart_album_id}/mode``."""

    model_config = example(mode='add_only')

    mode: CalendarAlbumMode


# --- notes ---------------------------------------------------------------------------------


class EventPatch(LibraryWire):
    """``PATCH {L}/events/{event_id}``: a stale `expected_revision` answers 409; `note: null` clears."""

    model_config = example(note='We stayed an extra night.', expected_revision=2)

    note: Note | None = Field(default=None, description='1 to 2,000 characters, or null to clear.')
    expected_revision: int = Field(ge=0, description='The `revision` of the event edited.')

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        if 'note' not in self.model_fields_set:
            raise ValueError('give a note, or null to clear it')
        return self


class CollectionHit(PictureRedaction):
    """A collection (event, trip, album or memory) found by the words of its title or note."""

    model_config = example(
        kind='trip',
        kind_label='Trip',
        collection_id=EVENT_ID,
        title='Lisbon, June 2026',
        snippet='We stayed an extra night.',
        photo_count=120,
        cover_url=f'{_LIB}/photos/{IMAGE_ID}/thumbnail',
        redact=[],
        redact_pending=False,
    )

    kind: CollectionKind
    kind_label: str = Field(description="The kind in the library's language.")
    collection_id: str = Field(description='The wire id of the event, trip, album or memory.')
    title: str
    snippet: str | None = Field(
        description='The matching line of the note; null for a title match.'
    )
    photo_count: int = Field(ge=0)
    cover_url: str | None


# --- birth dates ----------------------------------------------------------------------------


class BirthDate(LibraryWire):
    """A birth date, with or without the year. The answer and the request share this shape.

    29 February is allowed with or without a year. The year bounds are the stored check
    (1850 to 2200); a date in the future is refused by the service, which knows today.
    """

    model_config = example(month=3, day=14, year=2019)

    month: int = Field(ge=1, le=12)
    day: int = Field(ge=1, le=31)
    year: int | None = Field(ge=1850, le=2200)

    @model_validator(mode='after')
    def _the_month_has_the_day(self) -> Self:
        if self.day > _MAX_DAYS[self.month]:
            raise ValueError(f'month {self.month} has no day {self.day}')
        return self


# --- memories: requests and the candidates read -----------------------------------------------


class MemoryPhotosAddRequest(LibraryWire):
    """``POST {L}/memories/{memory_id}/photos``: answers the `Memory`."""

    model_config = example(image_ids=[IMAGE_ID])

    image_ids: list[str] = Field(min_length=1, max_length=MAX_MEMORY_ADD)


class MemoryCandidatesQuery(PageQuery):
    """``GET {L}/memories/{memory_id}/candidates``: the paging query."""


class MemoryCandidate(PhotoTile):
    """A photo of a memory's period that is not in it, with a served mark for a utility photo."""

    model_config = example(**sample(PhotoTile), mark=None)

    mark: str | None = Field(
        description='The served word when it is a utility photo (a receipt, a screenshot); else null.'
    )


class MemoryCandidates(LibraryResponse):
    """``GET {L}/memories/{memory_id}/candidates``: the photos of the days of the memory that it does not hold
    (and that a photo a person adds may be: not trashed, hidden or left out by a rule), newest first, paged
    by cursor."""

    model_config = example(memory_id=MEMORY_ID, photos=[sample(MemoryCandidate)], next_cursor=None)

    memory_id: str
    photos: list[MemoryCandidate] = Field(max_length=MAX_PAGE)
    next_cursor: str | None


class SmartAlbumCandidates(LibraryResponse):
    """``GET {L}/smart_albums/{smart_album_id}/candidates``: the photos of the entry's window the album does not
    hold (a utility photo, or one taken out), as the same tile a memory's candidates are, paged by cursor."""

    model_config = example(
        smart_album_id=SMART_ALBUM_ID, photos=[sample(MemoryCandidate)], next_cursor=None
    )

    smart_album_id: str
    photos: list[MemoryCandidate] = Field(max_length=MAX_PAGE)
    next_cursor: str | None


# --- the view beacon -------------------------------------------------------------------------


class PhotosViewedRequest(LibraryWire):
    """``POST {L}/photos/viewed``: answers 204."""

    model_config = example(image_ids=[IMAGE_ID])

    image_ids: list[str] = Field(min_length=1, max_length=MAX_VIEWED)


# --- the ranking that learns -----------------------------------------------------------------


class RankingStatus(LibraryResponse):
    """``GET {L}/memories_ranking``: where the learned ranking stands and what it would change."""

    model_config = example(
        state='offered',
        state_label='Ready',
        reason=None,
        n_decisions=64,
        n_saved=40,
        n_dismissed=24,
        fitted_at='2026-11-26T03:10:00Z',
        auc_fitted=0.78,
        auc_default=0.69,
        weights={'size': 1.1, 'people': 1.4, 'novelty': 0.5},
        default_weights={'size': 1.0, 'people': 1.0, 'novelty': 0.6},
        fitted_weights={'size': 1.1, 'people': 1.4, 'novelty': 0.5},
        kind_sentences=['You saved 12 of 14 trip memories'],
    )

    state: RankingState
    state_label: str = Field(description='The served word for `state`.')
    reason: str | None = Field(
        description='The served sentence for `not_enough` and `no_gain`; null otherwise.'
    )
    n_decisions: int = Field(ge=0)
    n_saved: int = Field(ge=0)
    n_dismissed: int = Field(ge=0)
    fitted_at: str | None
    auc_fitted: float | None = Field(description='On the held-out choices.')
    auc_default: float | None = Field(description='The default weights on the same choices.')
    weights: dict[str, float] = Field(description='The weights the build and the pick use now.')
    default_weights: dict[str, float]
    fitted_weights: dict[str, float] | None = Field(description='Null until a fit is stored.')
    kind_sentences: list[str] = Field(description='One served sentence per kind with 5 decisions.')


class RankingPatch(LibraryWire):
    """``PATCH {L}/memories_ranking``: `on` only from `offered`; `reset` is `off` and forgets the fit."""

    model_config = example(state='on', reset=False)

    state: RankingSwitch
    reset: bool = False

    @model_validator(mode='after')
    def _reset_means_off(self) -> Self:
        if self.reset and self.state != 'off':
            raise ValueError('reset goes with state off')
        return self


WIRE_MODELS = collect_wire_models(__name__, globals())
