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
detail, the summary, the timeline, the acts, trash, albums, places, search and facets. The saved
rules and smart albums are ``library_rules``.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.capture_metadata import ExifStatus, OffsetSource, TimePrecision, TimeSource
from src.domain.library_filter import Quality


Visibility = Literal['default', 'favourites', 'archived', 'hidden', 'trash']
Pick = Literal['pick', 'reject', 'none']
ExclusionLevel = Literal['show_less', 'block', 'hide']
Badge = Literal['archived', 'hidden', 'trashed', 'location', 'edited', 'live', 'raw', 'stack']
SourceState = Literal['present', 'moved', 'missing']
FileRole = Literal['motion', 'edited', 'recipe', 'raw', 'sidecar']
Granularity = Literal['year', 'month', 'day']
TimelineOrder = Literal['taken', 'added']
AlbumKind = Literal['manual', 'favourites']
AlbumSort = Literal['position', 'taken_asc', 'taken_desc']
PlaceLevel = Literal['country', 'admin1', 'locality']
SuggestKind = Literal['place', 'keyword', 'album', 'class', 'camera', 'text', 'person']
FacetField = Literal[
    'year', 'class_name', 'place_country', 'camera_model', 'lens_model', 'keyword', 'person'
]

MAX_SELECTION_IDS = 5_000
MAX_PAGE = 500
DEFAULT_PAGE = 200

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
        alt='Photo of 14 June 2019 in Lisbon',
        stack_size=None,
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
        label='Lisbon, Portugal',
    )

    country: PlaceRef | None
    admin1: PlaceRef | None
    locality: PlaceRef | None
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

    model_config = example(role='raw', display_name='IMG_0042.RAF', path='/curation/files/raw')

    role: FileRole
    display_name: str
    path: str = Field(description='The served path of the file.')


class PhotoPersonWire(LibraryResponse):
    model_config = example(person_id=PERSON_ID, name='Ana')

    person_id: str
    name: str | None = Field(description='Null while the person is unnamed.')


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
    )

    image_id: str
    file_name: str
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


class NeighboursQuery(LibraryFilter):
    context: str = Field(
        default='timeline',
        description='`timeline`, `album:<id>`, `smart_album:<id>`, `search:<token>` or `track:<id>`.',
    )


class PhotoNeighbours(LibraryResponse):
    model_config = example(
        previous_image_id=None,
        next_image_id=IMAGE_ID,
        position=0,
        total=412,
        total_capped=False,
        total_unknown=False,
    )

    previous_image_id: str | None
    next_image_id: str | None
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


class TrashTile(PhotoTile):
    model_config = example(**sample(PhotoTile), trashed_at='2026-11-01T10:00:00', days_left=12)

    trashed_at: str
    days_left: int


class TrashVideoTile(LibraryResponse):
    """A video in the trash: the file's name (never its storage key) and the days it has left."""

    model_config = example(
        video_id=IMAGE_ID,
        file_name='IMG_0042.MOV',
        start_utc='2026-05-01T09:30:00',
        duration_s=12.5,
        trashed_at='2026-11-01T10:00:00',
        days_left=12,
    )

    video_id: str
    file_name: str
    start_utc: str | None
    duration_s: float | None
    trashed_at: str
    days_left: int


class TrashTrackTile(LibraryResponse):
    """A GPX track in the trash."""

    model_config = example(
        track_id=IMAGE_ID,
        file_name='walk.gpx',
        start_utc='2026-05-01T09:30:00',
        n_points=1200,
        trashed_at='2026-11-01T10:00:00',
        days_left=12,
    )

    track_id: str
    file_name: str
    start_utc: str | None
    n_points: int
    trashed_at: str
    days_left: int


class MediaTrashRequest(LibraryWire):
    """``POST {L}/videos/trash`` and ``/restore``, ``POST {L}/tracks/trash`` and ``/restore``."""

    model_config = example(ids=[IMAGE_ID], dry_run=False)

    ids: list[str] = Field(min_length=1, max_length=MAX_SELECTION_IDS)
    dry_run: bool = False


class MediaTrashResponse(LibraryResponse):
    """What a move changed (or, on a dry run, would change); the operation to undo it by."""

    model_config = example(n_changed=2, dry_run=False, op_id=ALBUM_ID)

    n_changed: int = Field(
        description='Rows moved; an id of another project or an unknown id is skipped.'
    )
    dry_run: bool
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null on a dry run.'
    )


class TrashPage(CountedPage):
    model_config = page_example(
        photos=[sample(TrashTile)],
        videos=[],
        tracks=[],
        n_videos=0,
        n_tracks=0,
        retention_days=30,
    )

    photos: list[TrashTile]
    videos: list[TrashVideoTile] = Field(
        default_factory=list, description='Filled for `kind=video`.'
    )
    tracks: list[TrashTrackTile] = Field(
        default_factory=list, description='Filled for `kind=track`.'
    )
    n_videos: int = Field(
        default=0, description='Trashed videos (the tab counts), capped at 10,001.'
    )
    n_tracks: int = Field(default=0, description='Trashed GPS tracks, capped at 10,001.')
    retention_days: int


class KeptProject(LibraryResponse):
    """A project whose trained model still uses copies of erased photos."""

    model_config = example(project='cars', n_photos=3)

    project: str
    n_photos: int


class KeptForModels(LibraryResponse):
    """Copies kept because a trained model used them; the backend writes the sentence."""

    model_config = examples(
        {'n_photos': 0, 'projects': [], 'sentence': ''},
        {
            'n_photos': 5,
            'projects': [
                {'project': 'cars', 'n_photos': 3},
                {'project': 'vans', 'n_photos': 2},
            ],
            'sentence': '5 photos stay as training data of the models of cars and vans.',
        },
    )

    n_photos: int
    projects: list[KeptProject]
    sentence: str = Field(description='The served sentence; empty when nothing is kept.')


class TrashEmptyRequest(LibraryWire):
    model_config = example(dry_run=True, confirm_count=None)

    dry_run: bool = False
    confirm_count: int | None = Field(
        default=None, ge=0, description='The count the person saw; required unless a dry run.'
    )

    @model_validator(mode='after')
    def _confirmed(self) -> Self:
        if not self.dry_run and self.confirm_count is None:
            raise ValueError('confirm_count is required unless dry_run')
        return self


class TrashEmptyJobResult(LibraryResponse):
    """The ``result`` of the empty-trash job."""

    model_config = example(
        n_photos=12,
        n_items=20,
        n_faces=9,
        n_videos=1,
        n_tracks=2,
        n_track_points=2400,
        kept_for_models=sample(KeptForModels),
    )

    n_photos: int
    n_items: int
    n_faces: int
    n_videos: int = 0
    n_tracks: int = 0
    n_track_points: int = 0
    kept_for_models: KeptForModels


class TrashEmptyResponse(LibraryResponse):
    """``POST {L}/trash/empty``: the dry-run counts, or the job that does it."""

    model_config = example(
        dry_run=True,
        n_photos=12,
        n_items=20,
        n_faces=9,
        n_videos=1,
        n_tracks=2,
        n_track_points=2400,
        kept_for_models=sample(KeptForModels, 1),
        job_id=None,
    )

    dry_run: bool
    n_photos: int
    n_items: int
    n_faces: int
    n_videos: int = 0
    n_tracks: int = 0
    n_track_points: int = 0
    kept_for_models: KeptForModels
    job_id: str | None = Field(description='Null on a dry run.')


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


class SearchQuery(LibraryFilter, PageQuery):
    q: str | None = Field(default=None, max_length=500)
    example_image_id: str | None = Field(default=None, description='Find photos like this one.')


class SearchTile(PhotoTile):
    model_config = example(**sample(PhotoTile), score=0.41)

    score: float


class LibrarySearch(CountedPage):
    model_config = page_example(photos=[sample(SearchTile)], query_echo='beach')

    photos: list[SearchTile]
    query_echo: str = Field(description='The query as it was understood.')


class SuggestQuery(LibraryWire):
    model_config = example(q='lis')

    q: str = Field(min_length=1, max_length=200)


class SuggestItem(LibraryResponse):
    model_config = example(kind='place', label='Portugal', filter={'place': ['country:PT']})

    kind: SuggestKind
    label: str
    filter: LibraryFilter = Field(description='The filter to apply when the person picks it.')


class SearchSuggest(LibraryResponse):
    model_config = example(items=[sample(SuggestItem)])

    items: list[SuggestItem]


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
    model_config = example(fields={'class_name': [sample(FacetValue)]})

    fields: dict[FacetField, list[FacetValue]]


class ByContentResponse(LibraryResponse):
    """``GET {L}/photos/by_content/{image_id}``: is a workspace project's image in this library."""

    model_config = example(image_id=IMAGE_ID, present=True)

    image_id: str
    present: bool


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
