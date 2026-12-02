"""Wire models of the gallery's "organise" phase, and the photo models every phase shares.

Spec: ``10_p2a1_organise.md`` section 3, with chapter 4's ``INTERFACE.md`` (sections 3, 4, 5, 8)
winning where they differ: a list answers ``next_cursor``, ``total``, ``total_capped`` and
``total_unknown``; no field names the search service, a projection or a drain; ids are wire ids
(an ``image_id``, an ``album_id``), never integer keys.

Requests are validated as they are (``extra='forbid'``: a misspelt field is a 422). Responses mark
every field required in the exported schema, so the generated TypeScript has no optional answer
field. Each model carries one example in ``json_schema_extra``; the frontend stubs use them.
``WIRE_MODELS`` is every model of the file; the exporter writes them into
``contracts/openapi/library_models.json``.

What stays here: the shared bases and examples, the filter and the selection, the photo tile and
detail, the summary, the timeline, the acts, albums, places and facets. The trash is
``library_trash``; the saved rules and smart albums are ``library_rules``; the search and its
suggestions are ``library_search``.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.domain.capture_metadata import ExifStatus, OffsetSource, TimePrecision, TimeSource
from src.domain.colours import index_of
from src.domain.library_filter import Quality


Visibility = Literal['default', 'favourites', 'archived', 'hidden', 'trash']
Pick = Literal['pick', 'reject', 'none']
ExclusionLevel = Literal['show_less', 'block', 'hide']
Badge = Literal['archived', 'hidden', 'trashed', 'location', 'edited', 'live', 'raw', 'stack']
SourceState = Literal['present', 'moved', 'missing']
FileRole = Literal['motion', 'edited', 'recipe', 'raw', 'sidecar', 'subtitle']
Granularity = Literal['year', 'month', 'day']
TimelineOrder = Literal['taken', 'added']
AlbumKind = Literal['manual', 'favourites']
MediaKind = Literal['photo', 'video']
AlbumSort = Literal['position', 'taken_asc', 'taken_desc']
PlaceLevel = Literal['country', 'admin1', 'locality', 'point']
FacetField = Literal[
    'year', 'class_name', 'place_country', 'camera_model', 'lens_model', 'keyword', 'person'
]

MAX_SELECTION_IDS = 5_000
MAX_PAGE = 500
DEFAULT_PAGE = 200
MAX_REACH = 25
MAX_RULE_JSON = 16_384

IMAGE_ID = '3fa85f64-5717-4562-b3fc-2c963f66afa6'
PERSON_ID = '5d0b8a0e-1c0e-4f7e-8d3a-0a4c9a2b7e11'
ALBUM_ID = '0b6f6c3e-52f0-4a61-9d3c-1f0f4ea3c1aa'
FACE_ID = '9a3f0c52-3f7a-4a42-9d52-0cf5d2f0a001'
BOX = [0.3, 0.1, 0.5, 0.4]


def examples(*items: dict[str, Any]) -> ConfigDict:
    """The examples of a model, as the config that carries them."""
    return ConfigDict(json_schema_extra={'examples': list(items)})


def example(**data: Any) -> ConfigDict:
    """The one example of a model, as the config that carries it."""
    return examples(data)


def sample(model: type[BaseModel], index: int = 0) -> dict[str, Any]:
    """An example of ``model`` (made by ``example``), to nest in another example."""
    extra = model.model_config.get('json_schema_extra')
    if not isinstance(extra, dict):
        raise TypeError(f'{model.__name__} has no example')
    found: list[dict[str, Any]] = extra['examples']  # type: ignore[assignment]
    return found[index]


class LibraryWire(BaseModel):
    """A request model: unknown fields are refused."""

    model_config = ConfigDict(extra='forbid')


class LibraryResponse(LibraryWire):
    """An answer model: every field is required in the exported schema, defaults included."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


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


class TrashQuery(PageQuery):
    """``GET {L}/trash``: the page query and which kind of media to list."""

    model_config = example(cursor=None, limit=100, kind='photo')

    kind: Literal['photo', 'video', 'track'] = Field(
        default='photo', description='The kind listed; a photo list is the default.'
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
        default=None, description='Any of these colour names, as `colours` serves them.'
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
        thumbhash='YJqGPQw7sFlslqhFafSE+Q6oJ1h2iHB2Rw==',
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
    model_config = example(class_name='car', count=2)

    class_name: str
    count: int


class PhotoText(LibraryResponse):
    model_config = example(ocr='TAP Air Portugal', available=True)

    ocr: str = Field(description='The text read in the photo; empty when none.')
    available: bool = Field(description='False while the text has not been read yet.')


class AlbumRef(LibraryResponse):
    model_config = example(album_id=ALBUM_ID, title='Portugal 2019')

    album_id: str
    title: str


class PhotoAnnotations(LibraryResponse):
    model_config = example(
        favourite=False, pick='none', archived=False, hidden=False, trashed_at=None
    )

    favourite: bool
    pick: Pick
    archived: bool
    hidden: bool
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
        motion_note=None,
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
    motion_note: str | None = Field(
        default=None,
        description='A sentence saying why the clip of a motion photo was not taken out of the file '
        '(a clip that lies outside the file, is not a video, is too large or is in a form not '
        'supported yet); null for every other photo.',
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
        description='Per signal: photos done, pending, failed.'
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
        count=412,
        first_taken_local='2019-06-01T08:00:00',
        last_taken_local='2019-06-30T21:10:00',
    )

    key: str
    label: str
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


class NeighboursQuery(LibraryFilter, SearchTerms):
    model_config = example(context='timeline', order='added', favourite=True)

    context: str = Field(
        default='timeline',
        description=(
            '`timeline` (the list the library filter describes: an album, a person, a place, '
            'Hidden and every other filter-defined list), `smart_album:<id>`, `search` (the '
            'ranked list of `q` or `example_image_id` inside the filter) or `track:<id>` (the '
            'photos taken along a track, oldest first).'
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
    )

    before: list[str] = Field(
        description='Up to `reach` photo ids before the photo in the list, nearest first.'
    )
    after: list[str] = Field(
        description='Up to `reach` photo ids after the photo in the list, nearest first.'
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


class Album(LibraryResponse):
    model_config = example(
        album_id=ALBUM_ID,
        kind='manual',
        title='Portugal 2019',
        description=None,
        cover_url=None,
        sort='position',
        member_count=120,
        revision=3,
    )

    album_id: str
    kind: AlbumKind = Field(description='`favourites` is served and cannot be edited or deleted.')
    title: str
    description: str | None
    cover_url: str | None
    sort: AlbumSort
    member_count: int
    revision: int


class Albums(CountedPage):
    model_config = page_example(albums=[sample(Album)])

    albums: list[Album]


class AlbumCreate(LibraryWire):
    model_config = example(title='Portugal 2019', sort='position')

    title: str = Field(min_length=1, max_length=200)
    description: str | None = None
    sort: AlbumSort = 'position'


class AlbumPatch(LibraryWire):
    model_config = example(title='Lisbon', expected_revision=3)

    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None
    cover_image_id: str | None = None
    sort: AlbumSort | None = None
    expected_revision: int = Field(description='The `revision` edited against; 409 on a mismatch.')


class AlbumReorderRequest(LibraryWire):
    model_config = example(image_ids=[IMAGE_ID], after_image_id=None, expected_revision=3)

    image_ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)
    after_image_id: str | None = Field(
        description='Place them after this photo; null puts them first.'
    )
    expected_revision: int


class PlacesQuery(LibraryFilter, PageQuery):
    level: PlaceLevel = 'country'
    parent: str | None = Field(default=None, description='The `key` of the place to drill into.')


class PlaceEntry(LibraryResponse):
    model_config = example(
        key='country:PT',
        name='Portugal',
        photo_count=1200,
        cover_url=f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
    )

    key: str
    name: str
    photo_count: int
    cover_url: str | None


class Places(CountedPage):
    model_config = page_example(level='country', places=[sample(PlaceEntry)])

    level: PlaceLevel
    places: list[PlaceEntry]


class FacetsQuery(LibraryFilter):
    model_config = example(fields=['class_name', 'year'], limit=20)

    fields: list[FacetField] = Field(min_length=1)
    limit: int = Field(default=20, ge=1, le=100, description='Values per field.')


class FacetValue(LibraryResponse):
    model_config = example(value='car', label='car', count=340)

    value: str
    label: str
    count: int


class Facets(LibraryResponse):
    model_config = example(
        fields={'class_name': [sample(FacetValue)]}, values_total={'class_name': 41}
    )

    fields: dict[FacetField, list[FacetValue]]
    values_total: dict[FacetField, int] = Field(
        description='How many distinct values each field has in the list the filter keeps, before '
        '`limit` cut the values served in `fields`.'
    )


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


class FolderNode(LibraryResponse):
    """One child of a folder: a source folder, the uploads node, or a folder below."""

    model_config = example(
        name='2019', path='source/nas/Trips/2019', count=1240, count_capped=False,
        count_unknown=False, has_children=True,
    )  # fmt: skip

    name: str = Field(description='Served: the source name, "Uploads" or the folder name.')
    path: str = Field(description='Pass as `path` to open this folder, or as `folder` to a list.')
    count: int = Field(ge=0, description='Stored photos in the folder and below.')
    count_capped: bool = Field(description='At least `count` (the count stops at the list cap).')
    count_unknown: bool = Field(description='The count timed out; `count` means nothing.')
    has_children: bool


class Folders(CountedPage):
    """``GET {L}/folders``: the children of one folder, paged by name. Videos are not counted."""

    model_config = page_example(
        path='source/nas/Trips',
        folders=[sample(FolderNode)],
        sentence='Counts are photos; videos in the same folders are on the videos page.',
        count_in_timeline=None,
        count_in_timeline_capped=False,
        timeline_note=None,
    )

    path: str = Field(description='The folder listed; empty for the top level.')
    folders: list[FolderNode]
    sentence: str
    count_in_timeline: int | None = Field(
        description='Photos the timeline shows for this folder under the view rules; null at the '
        'top level.'
    )
    count_in_timeline_capped: bool
    timeline_note: str | None = Field(
        description='Served: why the timeline count and the folder count differ.'
    )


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
