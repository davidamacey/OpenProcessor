"""Wire models of the gallery's "organize" phase, and the photo models every phase shares.

Spec: ``10_p2a1_organise.md`` section 3, with chapter 4's ``INTERFACE.md`` (sections 3, 4, 5, 8)
winning where they differ: a list answers ``next_cursor``, ``total``, ``total_capped`` and
``total_unknown``; no field names the search service, a projection or a drain; ids are wire ids
(an ``image_id``, an ``album_id``), never integer keys.

Requests are validated as they are (``extra='forbid'``: a misspelt field is a 422). Responses mark
every field required in the exported schema, so the generated TypeScript has no optional answer
field. Each model carries one example in ``json_schema_extra``; the frontend stubs use them.
``WIRE_MODELS`` is every model of the file; the exporter writes them into
``contracts/openapi/library_models.json``.

What stays here: the filter and the selection, the photo tile and
detail, the summary, the timeline, the acts, albums, places and facets. The trash is
``library_trash``; the saved rules and smart albums are ``library_rules``; the search and its
suggestions are ``library_search``. The bases and example helpers are in ``wire_base``.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from src.domain import phone_words
from src.domain.capture_metadata import ExifStatus, OffsetSource, TimePrecision, TimeSource
from src.domain.colours import index_of
from src.domain.display_names import class_display_name
from src.domain.library_filter import Quality
from src.domain.motion_photo import MotionRefusalCode
from src.domain.title_words import MAX_TITLE_CHARS
from src.schemas.curation.phone_hints import PhotoHint
from src.schemas.curation.wire_base import LibraryResponse, LibraryWire, example, sample


Visibility = Literal['default', 'favourites', 'archived', 'hidden', 'trash']
PlateMatch = Literal['exact', 'fragment', 'fuzzy']
Pick = Literal['pick', 'reject', 'none']
ExclusionLevel = Literal['show_less', 'block', 'hide']
Badge = Literal['archived', 'hidden', 'trashed', 'location', 'edited', 'live', 'raw', 'stack']
SourceState = Literal['present', 'moved', 'missing']
FileRole = Literal['motion', 'edited', 'recipe', 'raw', 'sidecar', 'subtitle']
Granularity = Literal['year', 'month', 'day']
TimelineOrder = Literal['taken', 'added']
MediaKind = Literal['photo', 'video']

MAX_SELECTION_IDS = 5_000
MAX_PAGE = 500
DEFAULT_PAGE = 200
MAX_REACH = 25
MAX_RULE_JSON = 16_384

IMAGE_ID = '3fa85f6457174562b3fc2c963f66afa6'
PERSON_ID = '5d0b8a0e-1c0e-4f7e-8d3a-0a4c9a2b7e11'
ALBUM_ID = '0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa'
FACE_ID = '9a3f0c52-3f7a-4a42-9d52-0cf5d2f0a001'
BOX = [0.3, 0.1, 0.5, 0.4]


class CountedPage(LibraryResponse):
    """A list answer: the page cursor and the totals rule of the storage design (cap 10,000)."""

    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )
    total: int = Field(description='Photos in the list; at most 10,000 when `total_capped`.')
    total_capped: bool = Field(default=False, description='The list has more than `total`.')
    total_unknown: bool = Field(
        default=False, description='The count timed out; `total` means nothing.'
    )


class PageQuery(LibraryWire):
    """The paging query of every list route."""

    model_config = example(cursor=None, limit=100)

    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=DEFAULT_PAGE, ge=1, le=MAX_PAGE)


class TitledPageQuery(PageQuery):
    """The paging query of a list a picker filters by what is typed: `q` is the beginnings of the words
    of a title (every word typed must begin a word of it), after trimming; blank means no filter."""

    q: str | None = Field(
        default=None,
        max_length=MAX_TITLE_CHARS,
        description='Typed words: only the entries whose title has a word beginning with each of '
        'them, ignoring case and accents. Blank (after trimming) means no filter.',
    )


class TrashQuery(PageQuery):
    """``GET {L}/trash``: the page query and which kind of media to list."""

    model_config = example(cursor=None, limit=100, kind='photo')

    kind: Literal['photo', 'track'] = Field(
        default='photo',
        description='The kind listed: photos (videos are photos) or GPS tracks; photos by default.',
    )


def page_example(**data: Any) -> ConfigDict:
    """An example of a ``CountedPage`` of one row."""
    return example(**data, next_cursor=None, total=1, total_capped=False, total_unknown=False)


class LibraryFilter(LibraryWire):
    """The query parameters of every library list; each term narrows the list."""

    model_config = example(taken_from='2019-06-01', class_name=['car'], place=['country:PT'])

    taken_from: str | None = Field(
        default=None, description='ISO date or local date-time, no zone.'
    )
    taken_to: str | None = Field(default=None, description='ISO date or local date-time, no zone.')
    on_this_day: bool | None = None
    class_name: list[str] | None = Field(default=None, description='All of these classes, by name.')
    place: list[str] | None = Field(
        default=None, description='`country:PT`, `admin1:PT.14` or `locality:<geonames_id>`.'
    )
    geo_bbox: list[float] | None = Field(
        default=None, min_length=4, max_length=4, description='West, south, east, north.'
    )
    camera_model: list[str] | None = None
    lens_model: list[str] | None = None
    keyword: list[str] | None = Field(default=None, description='Keyword paths, with descendants.')
    favourite: bool | None = None
    pick: Pick | None = None
    album: str | None = Field(default=None, description='An `album_id`.')
    not_in_album: bool | None = None
    has_location: bool | None = None
    text: str | None = Field(default=None, description='Text read in the photo; quoted is exact.')
    smart_album: str | None = Field(default=None, description='A `smart_album_id`.')
    person: list[str] | None = Field(default=None, description='All of these `person_id`s.')
    person_any: list[str] | None = Field(default=None, description='Any of these `person_id`s.')
    visibility: Visibility = Field(
        default='default', description='`default` leaves out archived, hidden and trashed photos.'
    )
    collapse_stacks: bool | None = Field(
        default=None,
        description='True shows each stack of near-copies once; left out, the timeline does.',
    )
    quality: Quality | None = Field(
        default=None, description='`low`: under the culling profile blur limit; `ok`: the others.'
    )
    event: list[str] | None = Field(default=None, description='Any of these `event_id`s.')
    trip: list[str] | None = Field(default=None, description='Any of these `event_id`s of a trip.')
    folder: str | None = Field(
        default=None, max_length=4096, description='A folder path, with the folders below it.'
    )
    rule: str | None = Field(
        default=None,
        max_length=MAX_RULE_JSON,
        description='A `library_rule/1` as JSON, ANDed with the other terms.',
    )
    size_min_bytes: int | None = Field(default=None, ge=0, description='File size, at least.')
    size_max_bytes: int | None = Field(default=None, ge=0, description='File size, at most.')
    colour: list[str] | None = Field(
        default=None, description='Any of these color names, as `colours` serves them.'
    )
    media_kind: MediaKind | None = Field(
        default=None, description='`video` lists videos only; `photo` leaves videos out.'
    )
    identity_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description='A plate text read in the photo; `ABC-123` and `ABC123` are the same plate. '
        'Refused with 400 `identity_text_off` while plate reading is off, `text_too_short` for a '
        'fragment under 3 letters or digits.',
    )
    identity_text_match: PlateMatch | None = Field(
        default=None,
        description='`exact` (the default): the whole plate. `fragment`: a part of it (3 characters or more). '
        '`fuzzy`: up to 2 wrong characters (3 to 12 characters).',
    )

    identity_text_to_check: bool | None = Field(
        default=None,
        description='`true` lists the photos holding a plate the two readers read differently, the ones '
        'to check. Refused with 400 `identity_text_off` while plate reading is off.',
    )

    @field_validator('rule')
    @classmethod
    def _rule_is_a_library_rule(cls, value: str | None) -> str | None:
        if value is not None:
            from src.schemas.curation.library_rules import LibraryRule

            LibraryRule.model_validate_json(value)
        return value

    @field_validator('colour')
    @classmethod
    def _colours_are_served(cls, value: list[str] | None) -> list[str] | None:
        for name in value or ():
            index_of(name)  # raises, naming the served colours
        return value

    @model_validator(mode='after')
    def _plate_match_names_a_plate(self) -> Self:
        if self.identity_text_match is not None and self.identity_text is None:
            raise ValueError('identity_text_match needs identity_text')
        return self

    @model_validator(mode='after')
    def _size_range_is_not_upside_down(self) -> Self:
        low, high = self.size_min_bytes, self.size_max_bytes
        if low is not None and high is not None and low > high:
            raise ValueError('size_min_bytes is above size_max_bytes')
        return self


class LibrarySelection(LibraryWire):
    """The photos an act applies to: named ids, all a filter (and its buckets) matches, or both at
    once (their union, one operation). Never an exclusion list."""

    model_config = example(image_ids=[IMAGE_ID])

    image_ids: list[str] | None = Field(default=None, min_length=1, max_length=MAX_SELECTION_IDS)
    filter: LibraryFilter | None = None
    buckets: list[str] | None = Field(
        default=None, description='Timeline buckets narrowing `filter`.'
    )

    @model_validator(mode='after')
    def _one_form(self) -> Self:
        if self.image_ids is None and self.filter is None:
            raise ValueError('give image_ids, a filter or both')
        if self.buckets is not None and self.filter is None:
            raise ValueError('buckets narrow a filter selection')
        return self


class LibraryOpResponse(LibraryResponse):
    """The answer of a bulk act: what a dry run would change, or what the operation changed."""

    model_config = example(
        dry_run=True, n_photos=12, changes={'favourite': 12}, op_id=None, job_id=None
    )

    dry_run: bool
    n_photos: int
    changes: dict[str, int] = Field(description='Photos changed, by field.')
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null on a dry run.'
    )
    job_id: str | None = Field(description='The job that finishes a large act; null when inline.')


class CaptureLocationWire(LibraryResponse):
    """A valid fix, signed decimal degrees (WGS 84)."""

    model_config = example(
        latitude=38.7223,
        longitude=-9.1393,
        altitude_m=12.0,
        accuracy_m=5.0,
        heading_deg=None,
        precision='exact',
        speed_mps=None,
        direction_ref=None,
        datum='WGS-84',
    )

    latitude: float
    longitude: float
    altitude_m: float | None = None
    accuracy_m: float | None = None
    heading_deg: float | None = None
    precision: Literal['exact', 'coarse'] = 'exact'
    speed_mps: float | None = None
    direction_ref: Literal['T', 'M'] | None = Field(default=None, description='North of heading.')
    datum: str | None = None


class CaptureWire(LibraryResponse):
    """The wire form of ``CaptureMetadata``: when, with what and where one photo was taken."""

    model_config = example(
        exif_status='ok',
        parser='capture@2',
        taken_local='2019-06-14T18:22:05',
        taken_utc='2019-06-14T17:22:05',
        offset_minutes=60,
        time_source='exif_original',
        offset_source='exif_offset',
        time_precision='second',
        camera_make='Fujifilm',
        camera_model='X-T3',
        lens_model='XF35mmF2',
        focal_length_mm=35.0,
        focal_length_35mm=52.0,
        orientation=1,
        location=sample(CaptureLocationWire),
        has_location=True,
        serial_suffix='4821',
        software='X-T3 Ver.5.10',
        title='Pastel de nata',
        caption='The first one of the trip.',
        keywords_read=['food', 'lisbon'],
    )

    exif_status: ExifStatus
    parser: str | None = None
    taken_local: str | None = Field(default=None, description='ISO 8601, no zone: wall-clock time.')
    taken_utc: str | None = Field(default=None, description='Set only when an offset is known.')
    offset_minutes: int | None = None
    time_source: TimeSource = 'none'
    offset_source: OffsetSource = 'none'
    time_precision: TimePrecision | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    orientation: int | None = None
    location: CaptureLocationWire | None = Field(
        default=None, description='Left out when the location policy forbids serving positions.'
    )
    has_location: bool = False
    serial_suffix: str | None = Field(default=None, description='Last four serial characters.')
    software: str | None = None
    title: str | None = None
    caption: str | None = None
    keywords_read: list[str] = Field(default_factory=list, description='Keywords in the file.')


class PhotoTile(LibraryResponse):
    """One photo in a grid."""

    model_config = example(
        image_id=IMAGE_ID,
        aspect=1.5,
        thumbhash='YtgJVZCDh4ePiIh3eFiHiYRwCYh3',
        thumbnail_url=f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
        taken_local='2019-06-14T18:22:05',
        favourite=False,
        pick='none',
        badges=['location', 'raw'],
        alt='Photo of June 14, 2019 at 6:22:05 PM in Lisbon',
        stack_size=None,
        motion_url=None,
        panorama=None,
        media_kind='photo',
        analysis_words=None,
        duration_s=None,
        duration_words=None,
        preview_url=None,
    )

    image_id: str
    aspect: float = Field(description='Width over height after rotation.')
    thumbhash: str | None = Field(description='Base64 ThumbHash placeholder; null until made.')
    thumbnail_url: str
    taken_local: str | None
    favourite: bool
    pick: Pick
    badges: list[Badge]
    alt: str = Field(description='Served alt text: date and place.')
    stack_size: int | None = Field(
        default=None, description='Photos in the stack the `stack` badge shows; null if none.'
    )
    motion_url: str | None = Field(
        default=None, description='The clip of a Live or motion photo, for hover play; else null.'
    )
    panorama: Literal['equirectangular'] | None = Field(
        default=None,
        description='The 360-degree kind: the GPano XMP `ProjectionType` value '
        '(https://developers.google.com/streetview/spherical-metadata); else null.',
    )
    media_kind: MediaKind = Field(default='photo', description='`video` for a video file.')
    analysis_words: str | None = Field(
        default=None,
        description='Served: why a video tile has no poster yet, e.g. `Analysing`; null otherwise.',
    )
    duration_s: float | None = Field(default=None, description='Length of a video; else null.')
    duration_words: str | None = Field(default=None, description='`duration_s` as `1:02`.')
    preview_url: str | None = Field(default=None, description='Silent hover preview, once made.')


class PlaceRef(LibraryResponse):
    model_config = example(key='country:PT', name='Portugal')

    key: str = Field(description='The `place` filter value of this place.')
    name: str


class PlaceWire(LibraryResponse):
    """Where a photo was taken, level by level."""

    model_config = example(
        country=sample(PlaceRef),
        admin1={'key': 'admin1:PT.14', 'name': 'Lisbon'},
        locality={'key': 'locality:2267057', 'name': 'Lisbon'},
        point={'key': 'point:fea28f69-7afa-460c-b270-61ef74cd340c', 'name': 'Belém Tower'},
        label='Near Belém Tower, Lisbon, Portugal',
    )

    country: PlaceRef | None
    admin1: PlaceRef | None
    locality: PlaceRef | None
    point: PlaceRef | None = Field(
        default=None,
        description='The landmark the photo was taken near (within 100 m), when the places-of-interest '
        'data set is loaded and the location policy is `store`; its `key` is `point:<id>`, '
        "the landmark's stable Overture id (a UUID): treat it as opaque.",
    )
    label: str


class ObjectCount(LibraryResponse):
    model_config = example(class_name='car', count=2, display_name='Car')

    class_name: str
    count: int

    @computed_field(description='The name to show; `class_name` is the id.')  # type: ignore[prop-decorator]  # pydantic documents decorating a property
    @property
    def display_name(self) -> str:
        return class_display_name(self.class_name)


class PhotoText(LibraryResponse):
    model_config = example(
        ocr='',
        available=False,
        failure='The reading engine stopped while it read this one.',
        retry_scope='ocr',
    )

    ocr: str = Field(description='The text read in the photo; empty when none.')
    available: bool = Field(
        description='False while the text has not been read yet, and when the read failed (see `failure`).'
    )
    failure: str | None = Field(
        default=None,
        description='A plain sentence that says why the read failed; null unless it did.',
    )
    retry_scope: Literal['ocr'] | None = Field(
        default=None,
        description='The reprocess scope that reads the text again (`POST /images/{image_id}/reprocess` with '
        '`scopes: [retry_scope]`); null when the read did not fail or no scope applies to this item.',
    )


IdentityTextState = Literal['off', 'pending', 'done', 'none_found']


class PhotoIdentityText(LibraryResponse):
    """What the plate reading found in a photo, for the info panel's one line. The readings
    themselves come from `GET {L}/photos/{image_id}/identity_text`."""

    model_config = example(state='done', count=2, to_check=1)

    state: IdentityTextState = Field(
        description='`off` while plate reading is off for the library, `pending` until the photo '
        'has been read, `done` when it holds a reading, `none_found` when it was read and holds none.'
    )
    count: int = Field(ge=0, description='Readings of the photo; 0 while `off`.')
    to_check: int = Field(
        ge=0, description='Readings whose two readers disagree: the person is asked to check them.'
    )


class AlbumRef(LibraryResponse):
    model_config = example(album_id=ALBUM_ID, title='Portugal 2019')

    album_id: str
    title: str


class PhotoAnnotations(LibraryResponse):
    model_config = example(
        favourite=False, pick='none', archived=False, hidden=False, locked=False, trashed_at=None
    )

    favourite: bool
    pick: Pick
    archived: bool
    hidden: bool
    locked: bool = Field(
        description='The photo or video is in the locked folder. Only a session that unlocked the folder is answered a locked item at all.'
    )
    trashed_at: str | None


class PhotoSignalWire(LibraryResponse):
    """One scored signal of a photo, with the model that made it."""

    model_config = example(value=0.82, model='sharpness', version='1')

    value: float | str
    model: str
    version: str


class PhotoFileWire(LibraryResponse):
    """One other file of a photo: motion clip, edited copy, recipe, raw file or sidecar."""

    model_config = example(
        role='raw',
        display_name='IMG_0042.RAF',
        size_bytes=25_400_000,
        format='RAF',
        path='/curation/files/raw',
    )

    role: FileRole
    display_name: str
    size_bytes: int = Field(description='The size of the file as stored, in bytes.')
    format: str = Field(
        description='The kind of file in words: JPEG, HEIC, CR2, AAE; empty if none.'
    )
    path: str = Field(description='The served path of the file.')


class PhotoPersonWire(LibraryResponse):
    model_config = example(person_id=PERSON_ID, name='Ana', age_years=7)

    person_id: str
    name: str | None = Field(description='Null while the person is unnamed.')
    age_years: int | None = Field(
        default=None,
        ge=0,
        description='Their age when the photo was taken; null without a birth year or a date.',
    )


class PhotoFaceWire(LibraryResponse):
    """One face of a photo, for the viewer's face boxes."""

    model_config = example(face_id=FACE_ID, box=BOX, person_id=PERSON_ID, name='Ana')

    face_id: str
    box: list[float] = Field(min_length=4, max_length=4, description='Normalized x1, y1, x2, y2.')
    person_id: str | None
    name: str | None


class PhotoMotion(LibraryResponse):
    """The refusal of a motion photo's clip, served on its detail."""

    model_config = example(
        code='outside_file',
        note='The motion clip is listed outside the file, so it was not taken out.',
    )

    code: MotionRefusalCode = Field(
        description="The check's refusal: a clip that lies outside the file, is not a video, is too large or is "
        'in a form not supported yet.'
    )
    note: str = Field(description='The served sentence for `code`.')


class ExcludedBy(LibraryResponse):
    """An exclusion rule that covers a photo, served on its detail."""

    model_config = example(
        rule_id='6e2a9c1d-3b7f-4f08-8a5d-2f4c1b9d7e30', level='show_less', reason_label='Ana'
    )

    rule_id: str
    level: ExclusionLevel
    reason_label: str = Field(description='Served: why the rule covers the photo.')


class PhotoDetail(LibraryResponse):
    """One photo with its provenance."""

    model_config = example(
        image_id=IMAGE_ID,
        file_name='IMG_0042.JPG',
        file_size_bytes=4_200_000,
        file_format='JPEG',
        folder='Trips/2019',
        source_state='present',
        width=4000,
        height=3000,
        capture=sample(CaptureWire),
        place=sample(PlaceWire),
        objects=[sample(ObjectCount)],
        text=sample(PhotoText),
        identity_text=sample(PhotoIdentityText),
        title=None,
        caption=None,
        keywords=['Travel/Portugal'],
        albums=[sample(AlbumRef)],
        annotations=sample(PhotoAnnotations),
        signals={'sharpness': sample(PhotoSignalWire)},
        track_id=None,
        near_dup_group_id=None,
        preview_url=f'/curation/projects/holiday/library/photos/{IMAGE_ID}/preview',
        file_url=f'/curation/projects/holiday/images/{IMAGE_ID}/file',
        people=[sample(PhotoPersonWire)],
        files=[sample(PhotoFileWire)],
        faces=[sample(PhotoFaceWire)],
        excluded_by=[sample(ExcludedBy)],
        has_text_lines=True,
        panorama=None,
        motion=None,
        media_kind='photo',
        hdr_kind='gain_map',
        hdr_label=phone_words.HDR_KIND_WORDS['gain_map'],
        phone_hints=[sample(PhotoHint)],
    )

    image_id: str
    file_name: str
    file_size_bytes: int = Field(
        description="The size of the photo's own (original) file in bytes."
    )
    file_format: str = Field(description='The kind of the original file in words: JPEG, HEIC, CR2.')
    folder: str
    source_state: SourceState
    width: int
    height: int
    capture: CaptureWire = Field(description='Effective capture; its `*_source` fields say whence.')
    place: PlaceWire | None
    objects: list[ObjectCount]
    text: PhotoText
    identity_text: PhotoIdentityText
    title: str | None
    caption: str | None
    keywords: list[str] = Field(description='Keyword paths.')
    albums: list[AlbumRef]
    annotations: PhotoAnnotations
    signals: dict[str, PhotoSignalWire]
    track_id: str | None
    near_dup_group_id: str | None
    preview_url: str
    file_url: str
    people: list[PhotoPersonWire]
    files: list[PhotoFileWire]
    faces: list[PhotoFaceWire]
    excluded_by: list[ExcludedBy] = Field(
        default_factory=list, description='The rules that cover the photo; empty when none.'
    )
    has_text_lines: bool = Field(
        default=False, description='Text lines with boxes can be had from `photos/{id}/text`.'
    )
    panorama: Literal['equirectangular'] | None = Field(
        default=None,
        description='The 360-degree kind: the GPano XMP `ProjectionType` value '
        '(https://developers.google.com/streetview/spherical-metadata); else null.',
    )
    media_kind: MediaKind = Field(
        default='photo', description='`video` for a video file; the viewer opens the video page.'
    )
    motion: PhotoMotion | None = Field(
        default=None,
        description='Why the clip of a motion photo was not taken out of the file; null for every other photo.',
    )

    hdr_kind: phone_words.HdrKind | None = Field(
        default=None, description="Read from the file's tags; null until the photo has been read."
    )
    hdr_label: str | None = Field(
        default=None, description='Served words for `hdr_kind`; else null.'
    )
    phone_hints: list[PhotoHint] = Field(
        default_factory=list,
        description="What phones read in the photo, after the server's own values and never merged "
        'into them; empty when none.',
    )


class CoverageCount(LibraryResponse):
    model_config = example(done=48000, pending=200, failed=10)

    done: int
    pending: int
    failed: int


class LibrarySummary(LibraryResponse):
    """``GET {L}``: counts and how far each signal has got."""

    model_config = example(
        photos_total=48210,
        videos_total=310,
        tracks_total=4,
        photos_undated=12,
        coverage={'faces': sample(CoverageCount)},
        favourites=120,
        albums=9,
        places_total=87,
        places_data_set='geonames-2026-11-24',
    )

    photos_total: int
    videos_total: int
    tracks_total: int
    photos_undated: int
    coverage: dict[str, CoverageCount] = Field(
        description='Per signal: photos done, pending, failed. Videos are not counted; their analysis is the jobs page `video_backlog`.'
    )
    favourites: int
    albums: int
    places_total: int
    places_data_set: str | None = Field(
        description=(
            'The version of the GeoNames place data loaded on this deployment (`geonames-<date>`); '
            'null while none is loaded, so no photo has a place name until '
            '`openprocessor places install` has run.'
        )
    )


class TimelineBucketsQuery(LibraryFilter):
    granularity: Granularity = 'month'


class TimelineBucket(LibraryResponse):
    model_config = example(
        key='2019-06',
        label='June 2019',
        short_label='Jun',
        noun='photo',
        count=412,
        first_taken_local='2019-06-01T08:00:00',
        last_taken_local='2019-06-30T21:10:00',
    )

    key: str
    label: str
    short_label: str = Field(description='A mark with little room: `Jun`, `2019`, `Jun 14`.')
    noun: str = Field(
        description='What `count` counts, singular: `video` on a list of videos, else `photo`.'
    )
    count: int
    first_taken_local: str | None
    last_taken_local: str | None


class TimelineBuckets(LibraryResponse):
    model_config = example(
        granularity='month',
        buckets=[sample(TimelineBucket)],
        undated_count=12,
        total=412,
        revision=7,
    )

    granularity: Granularity
    buckets: list[TimelineBucket]
    undated_count: int
    total: int = Field(description='Photos in all buckets; exact.')
    revision: int = Field(description='Changes whenever a bucket count changes.')


class TimelinePhotosQuery(LibraryFilter, PageQuery):
    model_config = example(bucket='2019-06', order='added', limit=100)

    bucket: str
    order: TimelineOrder = Field(default='taken', description='`added` is Recently added.')


class TimelinePhotos(CountedPage):
    model_config = page_example(bucket='2019-06', photos=[sample(PhotoTile)])

    bucket: str
    photos: list[PhotoTile]


class TimelineLocateQuery(LibraryFilter):
    model_config = example(date='2019-06-14', granularity='month')

    date: str | None = None
    image_id: str | None = None
    granularity: Granularity = 'month'

    @model_validator(mode='after')
    def _one_target(self) -> Self:
        if (self.date is None) == (self.image_id is None):
            raise ValueError('give exactly one of date or image_id')
        return self


class TimelineLocate(LibraryResponse):
    model_config = example(bucket='2019-06', index=41)

    bucket: str
    index: int = Field(description='Position of the date or photo inside the bucket.')


class SearchTerms(LibraryWire):
    """What a search looks for: the words, or a photo as the example."""

    model_config = example(q='beach')

    q: str | None = Field(default=None, max_length=500)
    example_image_id: str | None = Field(default=None, description='Find photos like this one.')
    language: str | None = Field(
        default=None,
        pattern=r'^[a-z]{2}$',
        description='The language `q` is in: the `language` the understood sentence served '
        '(`GET .../search/understand`). Without it the search reads the language of `q` itself.',
    )


class NeighboursQuery(LibraryFilter, SearchTerms):
    model_config = example(context='timeline', order='added', favourite=True)

    context: str = Field(
        default='timeline',
        description=(
            '`timeline` (the list the library filter describes: an album, a person, a place, '
            'Hidden and every other filter-defined list), `smart_album:<id>`, `colour:<name>` '
            '(the photos of one color, strongest first), `search` (the ranked list of `q` or '
            '`example_image_id` inside the filter) or `track:<id>` (the photos taken along a '
            'track, oldest first).'
        ),
    )
    order: TimelineOrder = Field(
        default='taken',
        description='The order of a `timeline` or `smart_album` list, as its grid sorts it.',
    )
    reach: int = Field(
        default=1,
        ge=1,
        le=MAX_REACH,
        description='How many photos to return on each side of the photo (1: the previous and next).',
    )


class PhotoNeighbours(LibraryResponse):
    model_config = example(
        before=[],
        after=[IMAGE_ID],
        position=0,
        total=412,
        total_capped=False,
        total_unknown=False,
        before_kinds=[],
        after_kinds=['photo'],
        before_thumbnail_urls=[],
        after_thumbnail_urls=[
            f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail?c=3f9a1c04d2b7'
        ],
        before_preview_urls=[],
        after_preview_urls=[
            f'/curation/projects/holiday/library/photos/{IMAGE_ID}/preview?c=3f9a1c04d2b7'
        ],
    )

    before: list[str] = Field(
        description='Up to `reach` photo ids before the photo in the list, nearest first.'
    )
    after: list[str] = Field(
        description='Up to `reach` photo ids after the photo in the list, nearest first.'
    )
    before_kinds: list[MediaKind] = Field(
        default_factory=list,
        description='The media kind of each id of `before`, same order; empty when not served.',
    )
    after_kinds: list[MediaKind] = Field(
        default_factory=list,
        description='The media kind of each id of `after`, same order; empty when not served.',
    )
    before_thumbnail_urls: list[str] = Field(
        default_factory=list,
        description='The served thumbnail url of each id of `before`, same order, with the content '
        'cache key; empty when not served.',
    )
    after_thumbnail_urls: list[str] = Field(
        default_factory=list,
        description='The served thumbnail url of each id of `after`, same order, with the content '
        'cache key; empty when not served.',
    )
    before_preview_urls: list[str] = Field(
        default_factory=list,
        description='The served preview url of each id of `before`, same order, with the content '
        'cache key: what the viewer loads ahead of a step; empty when not served.',
    )
    after_preview_urls: list[str] = Field(
        default_factory=list,
        description='The served preview url of each id of `after`, same order, with the content '
        'cache key; empty when not served.',
    )
    position: int | None = Field(description='Null when the photo is not in this context.')
    total: int
    total_capped: bool = False
    total_unknown: bool = False


class AnnotationSet(LibraryWire):
    model_config = example(favourite=True)

    favourite: bool | None = None
    pick: Pick | None = None
    archived: bool | None = None
    hidden: bool | None = None


class AnnotationsRequest(LibraryWire):
    """``POST {L}/photos/annotations``."""

    model_config = ConfigDict(
        **example(selection=sample(LibrarySelection), set=sample(AnnotationSet), dry_run=False),
        populate_by_name=True,
    )

    selection: LibrarySelection
    set_: AnnotationSet = Field(alias='set')
    dry_run: bool = False

    @model_validator(mode='after')
    def _sets_something(self) -> Self:
        if not self.set_.model_fields_set:
            raise ValueError('set names at least one field')
        return self


class TrashRequest(LibraryWire):
    """``POST {L}/photos/trash`` and ``/restore``, and add or remove on an album."""

    model_config = example(selection=sample(LibrarySelection), dry_run=True)

    selection: LibrarySelection
    dry_run: bool = False


class ByContentResponse(LibraryResponse):
    """``GET {L}/photos/by_content/{image_id}``: is a workspace project's image in this library."""

    model_config = example(image_id=IMAGE_ID, present=True)

    image_id: str
    present: bool


class PhotoTextLine(LibraryResponse):
    """One line of text read in a photo, in the displayed orientation."""

    model_config = example(
        seq=0,
        text='TAP Air Portugal',
        box=[0.12, 0.31, 0.48, 0.38],
        polygon=[[0.12, 0.31], [0.48, 0.31], [0.48, 0.38], [0.12, 0.38]],
        score=0.97,
    )

    seq: int = Field(ge=0, description='Reading order.')
    text: str = Field(description='Plain text: show it escaped, never as markup.')
    box: list[float] = Field(min_length=4, max_length=4, description='Normalized x1, y1, x2, y2.')
    polygon: list[list[float]] | None = Field(
        description='The line outline as normalized points; null when only the box is known.'
    )
    score: float | None = Field(description='How sure the reader is; null when unscored.')

    @model_validator(mode='after')
    def _box_is_inside_the_photo(self) -> Self:
        x1, y1, x2, y2 = self.box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError('box must be x1 < x2 and y1 < y2, inside 0 to 1')
        return self


class PhotoTextLines(LibraryResponse):
    """``GET {L}/photos/{image_id}/text``: the lines in reading order; bounded, so not paged."""

    model_config = example(image_id=IMAGE_ID, lines=[sample(PhotoTextLine)])

    image_id: str
    lines: list[PhotoTextLine]


WIRE_BASES: frozenset[type[BaseModel]] = frozenset({LibraryWire, LibraryResponse, CountedPage})


def collect_wire_models(
    module_name: str, namespace: dict[str, Any], bases: frozenset[type[BaseModel]] = frozenset()
) -> tuple[type[BaseModel], ...]:
    """Every model class defined in ``module_name``, in definition order, except ``bases``.

    The exporter writes these into ``contracts/openapi/library_models.json``; a model added to the
    file is exported without a second list to keep in step.
    """
    return tuple(
        v
        for v in namespace.values()
        if isinstance(v, type)
        and issubclass(v, BaseModel)
        and v.__module__ == module_name
        and v not in bases
    )


WIRE_MODELS = collect_wire_models(__name__, globals(), WIRE_BASES)
