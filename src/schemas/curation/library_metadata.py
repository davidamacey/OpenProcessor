"""Wire models of the gallery's "metadata" phase.

Spec: ``05_p2a0_metadata.md`` section 6, with chapter 4's ``INTERFACE.md`` winning where they
differ: a list answers ``next_cursor``, ``total``, ``total_capped`` and ``total_unknown``; an edit
is an operation (a ``label_operations`` row, undone by withdrawing its claims), so no field names a
projection or a drain; ids are wire ids. The base classes, ``CaptureWire`` and the examples helpers
come from ``library_organise`` (one copy); ``JobRef`` is ``JobRefWire``.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, ConfigDict, Field, field_validator, model_validator

from src.domain.library_operations import LISTED_OPERATION_KINDS
from src.schemas.curation.accounts import LabelledChoice
from src.schemas.curation.library_organise import (
    MAX_SELECTION_IDS,
    CaptureWire,
    CountedPage,
    LibraryResponse,
    LibraryWire,
    PageQuery,
    PhotoTile,
    collect_wire_models,
    example,
    page_example,
    sample,
)
from src.schemas.curation.privacy_display import PictureRedaction


SidecarDestination = Literal['mirror', 'beside_original']
OpValue = str | float | int | bool | None

MEDIA_ID = '3fa85f6457174562b3fc2c963f66afa6'
KEYWORD_ID = 'c2f1d7a4-6a41-4f0e-8d2b-5b1f0a6e9c01'
TRACK_ID = '6e4b7b52-0f1e-4c0c-9a5e-2f1f3c8d7a10'
OP_ID = 'op-7'


MAX_SHIFT_MINUTES: Final = 200 * 366 * 24 * 60
"""200 years: beyond any error of a camera clock, and small enough that the sum stays a date."""


def _no_nul(value: str) -> str:
    if '\x00' in value:
        raise ValueError('must not hold a NUL character')
    return value


NO_NUL: Final = AfterValidator(_no_nul)
"""For text a person types that is stored: PostgreSQL ``text`` and ``jsonb`` hold no NUL
(https://www.postgresql.org/docs/18/datatype-character.html)."""


# --- selection --------------------------------------------------------------


class MediaFilter(LibraryWire):
    """The terms that pick media without naming them; every term narrows."""

    model_config = example(camera_model='X-T3', serial_suffix='4821', has_location=False)

    camera_model: str | None = None
    serial_suffix: str | None = Field(
        default=None, description='The last 4 characters of the serial.'
    )
    taken_from: str | None = Field(
        default=None, description='ISO date or local date-time, no zone.'
    )
    taken_to: str | None = Field(default=None, description='ISO date or local date-time, no zone.')
    has_location: bool | None = None
    folder_prefix: str | None = None


class MediaSelection(LibraryWire):
    """The media an edit applies to: named ids, or all a filter matches. Never an exclusion list."""

    model_config = example(media_ids=[MEDIA_ID])

    media_ids: list[str] | None = Field(default=None, min_length=1, max_length=MAX_SELECTION_IDS)
    filter: MediaFilter | None = None

    @model_validator(mode='after')
    def _one_form(self) -> Self:
        if (self.media_ids is None) == (self.filter is None):
            raise ValueError('give exactly one of media_ids or filter')
        return self


# --- report and one media's metadata ----------------------------------------


class CameraRow(LibraryResponse):
    """One camera found in the library; the serial is shown as its last 4 characters."""

    model_config = example(
        make='Fujifilm',
        model='X-T3',
        serial_suffix='4821',
        photos=1200,
        videos=14,
        time_sources={'exif_original': 1190, 'gps_utc': 10},
        offsets={'+01:00': 1100, 'none': 100},
        first_taken='2016-05-01T09:00:00',
        last_taken='2019-08-31T21:10:00',
    )

    make: str | None
    model: str | None
    serial_suffix: str | None
    photos: int
    videos: int
    time_sources: dict[str, int] = Field(description='Photos by where their time came from.')
    offsets: dict[str, int] = Field(description='Photos by the UTC offset found.')
    first_taken: str | None
    last_taken: str | None


class MetadataReport(LibraryResponse):
    """``GET {L}/metadata/report``."""

    model_config = example(
        cameras=[sample(CameraRow)],
        undated=12,
        unreadable=1,
        with_location=800,
        tracks=4,
        parser='capture@2',
        time_source_labels={'exif_original': 'Camera clock', 'gps_utc': 'GPS time'},
        offset_labels={'none': 'Not recorded'},
        computed_at='2026-11-20T10:00:00Z',
        refreshing=False,
    )

    cameras: list[CameraRow]
    undated: int = Field(description='Files with no capture time.')
    unreadable: int
    with_location: int
    tracks: int
    parser: str = Field(description='The capture reader version that made these values.')
    time_source_labels: dict[str, str] = Field(
        description='The plain words for each key of any `time_sources`.'
    )
    offset_labels: dict[str, str] = Field(
        description='The plain words for each key of any `offsets` that is not an offset itself '
        '(a UTC offset such as `+01:00` stands for itself).'
    )
    computed_at: str | None = Field(
        description='When the job that made this report ran; null while there is none.'
    )
    refreshing: bool = Field(
        default=False, description='A newer report is being computed; this one may be out of date.'
    )


class OverrideRow(LibraryResponse):
    """One value a person set over what the file says."""

    model_config = example(field='taken_local', value='2019-06-14T18:22:05', op_id=OP_ID)

    field: str
    value: str | float | None
    op_id: str


class KeywordRef(LibraryResponse):
    model_config = example(keyword_id=KEYWORD_ID, path='Travel/Portugal', source='user')

    keyword_id: str
    path: str
    source: str = Field(description='Whether the file carried it or a person added it.')


class MediaMetadata(LibraryResponse):
    """``GET {L}/media/{media_id}/metadata``: what the file says beside what is served."""

    model_config = example(
        media_id=MEDIA_ID,
        read=sample(CaptureWire),
        effective=sample(CaptureWire),
        overrides=[sample(OverrideRow)],
        title=None,
        caption=None,
        keywords=[sample(KeywordRef)],
        track_id=None,
    )

    media_id: str
    read: CaptureWire
    effective: CaptureWire
    overrides: list[OverrideRow]
    title: str | None
    caption: str | None
    keywords: list[KeywordRef]
    track_id: str | None


# --- edits ------------------------------------------------------------------


class OpSample(LibraryResponse):
    """One medium of a dry run, before and after."""

    model_config = example(
        media_id=MEDIA_ID,
        before={'taken_local': '2019-06-14T18:22:05'},
        after={'taken_local': '2019-06-14T19:22:05'},
    )

    media_id: str
    before: dict[str, OpValue]
    after: dict[str, OpValue]


class MetadataOpResponse(LibraryResponse):
    """The answer of an edit: what a dry run would change, or the recorded operation."""

    model_config = example(
        dry_run=True, n_media=40, samples=[sample(OpSample)], op_id=None, job_id=None, sentence=None
    )

    dry_run: bool
    n_media: int
    samples: list[OpSample] = Field(description='A bounded sample of the changes.')
    op_id: str | None = Field(
        description='The recorded operation (undo it by id); null on a dry run.'
    )
    job_id: str | None = Field(description='The job that finishes a large edit; null when inline.')
    sentence: str | None = Field(
        default=None,
        description='Served, shown as it is, for an undo that has a sentence of its own (a drawn face removed); else null.',
    )


class CaptureTimeRequest(LibraryWire):
    """``POST {L}/media/capture_time``: shift the time, set a UTC offset, or set the time."""

    model_config = example(selection=sample(MediaSelection), shift_minutes=60, dry_run=True)

    selection: MediaSelection
    shift_minutes: int | None = Field(
        default=None,
        ge=-MAX_SHIFT_MINUTES,
        le=MAX_SHIFT_MINUTES,
        description='Minutes to move the time by, later when positive; at most 200 years either way.',
    )
    set_offset_minutes: int | None = Field(default=None, ge=-12 * 60, le=14 * 60)
    set_taken_local: str | None = Field(default=None, description='ISO 8601 local time, no zone.')
    dry_run: bool = False

    @model_validator(mode='after')
    def _one_change(self) -> Self:
        given = [
            v
            for v in (self.shift_minutes, self.set_offset_minutes, self.set_taken_local)
            if v is not None
        ]
        if len(given) != 1:
            raise ValueError(
                'give exactly one of shift_minutes, set_offset_minutes, set_taken_local'
            )
        return self


class LocationRequest(LibraryWire):
    """``POST {L}/media/location``; the location policy decides what is kept."""

    model_config = example(selection=sample(MediaSelection), lat=38.7223, lon=-9.1393, dry_run=True)

    selection: MediaSelection
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    altitude_m: float | None = None
    dry_run: bool = False


class TextRequest(LibraryWire):
    """``POST {L}/media/text``: an empty string clears the field, null leaves it."""

    model_config = example(selection=sample(MediaSelection), title='Lisbon', dry_run=True)

    selection: MediaSelection
    title: Annotated[str, Field(max_length=500), NO_NUL] | None = None
    caption: Annotated[str, Field(max_length=5000), NO_NUL] | None = None
    dry_run: bool = False

    @model_validator(mode='after')
    def _sets_something(self) -> Self:
        if self.title is None and self.caption is None:
            raise ValueError('give title or caption')
        return self


class KeywordsRequest(LibraryWire):
    """``POST {L}/media/keywords``: keyword paths such as ``Travel/Portugal``."""

    model_config = example(
        selection=sample(MediaSelection), add=['Travel/Portugal'], remove=[], dry_run=True
    )

    selection: MediaSelection
    add: list[str] = Field(default_factory=list, max_length=100)
    remove: list[str] = Field(default_factory=list, max_length=100)
    dry_run: bool = False

    @model_validator(mode='after')
    def _changes_something(self) -> Self:
        if not self.add and not self.remove:
            raise ValueError('add or remove at least one keyword')
        return self


# --- keywords ---------------------------------------------------------------


class Keyword(LibraryResponse):
    model_config = example(
        keyword_id=KEYWORD_ID,
        name='Portugal',
        parent_id=None,
        path='Travel/Portugal',
        count=212,
        source='user',
    )

    keyword_id: str
    name: str
    parent_id: str | None
    path: str
    count: int = Field(description='Media with this keyword, descendants included.')
    source: str = Field(description='Whether the files carried it or a person made it.')


class KeywordTree(CountedPage):
    model_config = page_example(keywords=[sample(Keyword)])

    keywords: list[Keyword]


class KeywordCreate(LibraryWire):
    model_config = example(name='Portugal', parent_id=None)

    name: str = Field(min_length=1, max_length=200)
    parent_id: str | None = None


class KeywordPatch(LibraryWire):
    model_config = example(name='Lisbon')

    name: str | None = Field(default=None, min_length=1, max_length=200)
    parent_id: str | None = None

    @model_validator(mode='after')
    def _changes_something(self) -> Self:
        if not self.model_fields_set & {'name', 'parent_id'}:
            raise ValueError('give name or parent_id')
        return self


# --- tracks -----------------------------------------------------------------


class TracksQuery(PageQuery):
    model_config = ConfigDict(
        populate_by_name=True, **example(**{'from': '2019-06-01'}, to='2019-06-30')
    )

    time_from: str | None = Field(default=None, alias='from', description='UTC date or date-time.')
    to: str | None = Field(default=None, description='UTC date or date-time.')


class TrackCard(LibraryResponse):
    model_config = example(
        track_id=TRACK_ID,
        title='GPS track of June 14, 2019',
        source_kind='gpx',
        source_label='GPX file',
        device='Garmin',
        file_name='lisbon.gpx',
        start_utc='2019-06-14T08:00:00Z',
        end_utc='2019-06-14T17:30:00Z',
        n_points=2400,
        bbox=[-9.2, 38.7, -9.1, 38.8],
        image_id=None,
    )

    track_id: str
    title: str = Field(
        description='What to call the track: "GPS track of June 14, 2019" for a GPX file, "Track from a '
        'video of ..." for one read from a video; the date is the day it starts. The file name is '
        '`file_name`, for a tooltip.'
    )
    source_kind: str = Field(description='Where the track came from: a GPX file, a video, ...')
    source_label: str = Field(description='`source_kind` in words for a chip: "GPX file", "Video".')
    device: str | None
    file_name: str
    start_utc: str
    end_utc: str
    n_points: int
    bbox: list[float] = Field(min_length=4, max_length=4, description='West, south, east, north.')
    image_id: str | None = Field(
        description='The video this track was read from; null for a GPX track.'
    )


class Tracks(CountedPage):
    model_config = page_example(tracks=[sample(TrackCard)])

    tracks: list[TrackCard]


class GpxFileResult(LibraryResponse):
    model_config = example(
        file_name='lisbon.gpx', accepted=True, track_ids=[TRACK_ID], code=None, sentence=None
    )

    file_name: str
    accepted: bool = Field(description='The file was read and its segments stored as tracks.')
    track_ids: list[str] = Field(
        description='The tracks the file made; empty when refused, or when no segment had a usable fix.'
    )
    code: Literal['too_large', 'not_gpx', 'dtd_forbidden', 'too_many_segments'] | None = Field(
        description='Why the file was refused; null when accepted.'
    )
    sentence: str | None = Field(description='Served words for the refusal; null when accepted.')


class GpxUpload(Tracks):
    """``POST {L}/library/tracks/gpx``: one answer per file, in the order sent. A refused file does not stop
    the others; `tracks` holds the cards of every track the accepted files made."""

    model_config = page_example(tracks=[sample(TrackCard)], files=[sample(GpxFileResult)])

    files: list[GpxFileResult]


class TrackQuery(LibraryWire):
    model_config = example(points_cursor=None, limit=500)

    points_cursor: str | None = Field(
        default=None, description='The `next_points_cursor` of the page before.'
    )
    limit: int = Field(default=500, ge=1, le=2000)


class TrackLine(LibraryResponse):
    """GeoJSON LineString of the simplified track; positions are ``[lon, lat]``."""

    model_config = example(type='LineString', coordinates=[[-9.14, 38.72], [-9.13, 38.73]])

    type: Literal['LineString']
    coordinates: list[list[float]]


class TrackPoint(LibraryResponse):
    model_config = example(
        t_utc='2019-06-14T08:00:05Z', lat=38.72, lon=-9.14, alt_m=20.0, speed_mps=1.4
    )

    t_utc: str
    lat: float
    lon: float
    alt_m: float | None
    speed_mps: float | None


class PhotoAlong(PictureRedaction):
    model_config = example(
        image_id=MEDIA_ID,
        thumbnail_url=f'/curation/projects/holiday/images/{MEDIA_ID}/thumbnail?c=0123456789ab',
        taken_utc='2019-06-14T09:12:00Z',
        lat=38.72,
        lon=-9.14,
        redact=[],
        redact_pending=False,
    )

    image_id: str
    thumbnail_url: str
    taken_utc: str
    lat: float
    lon: float


class Track(TrackCard):
    """``GET {L}/tracks/{track_id}``: the card, its line, one page of points and the photos along it."""

    model_config = example(
        **sample(TrackCard),
        line=sample(TrackLine),
        points=[sample(TrackPoint)],
        next_points_cursor=None,
        photos_along=[sample(PhotoAlong)],
    )

    line: TrackLine
    points: list[TrackPoint]
    next_points_cursor: str | None
    photos_along: list[PhotoAlong]


class GeotagRequest(LibraryWire):
    """``POST {L}/tracks/{track_id}/geotag``: place photos that have no position from the track."""

    model_config = example(
        selection=sample(MediaSelection), camera_offset_minutes=-60, dry_run=True
    )

    selection: MediaSelection | None = Field(
        default=None,
        description="Null means every photo with no position in the track's time range.",
    )
    camera_offset_minutes: int = Field(default=0, ge=-24 * 60, le=24 * 60)
    dry_run: bool = False


# --- videos, sidecars, operations -------------------------------------------


class VideoRow(LibraryResponse):
    model_config = example(
        image_id=MEDIA_ID,
        file_name='IMG_0100.MOV',
        taken_local='2019-06-14T18:30:00',
        duration_s=12.4,
        codec='hevc',
        has_track=False,
    )

    image_id: str
    file_name: str
    taken_local: str | None
    duration_s: float | None
    codec: str | None
    has_track: bool


class Videos(CountedPage):
    model_config = page_example(videos=[sample(VideoRow)])

    videos: list[VideoRow]


class SidecarExportRequest(LibraryWire):
    """``POST {L}/sidecars/export``: answers a ``JobRefWire``."""

    model_config = example(destination='mirror')

    selection: MediaSelection | None = Field(
        default=None, description='Null means every edited medium.'
    )
    destination: SidecarDestination = Field(
        default='mirror', description='`beside_original` is refused unless the operator enabled it.'
    )


class OperationRow(LibraryResponse):
    model_config = example(
        op_id=OP_ID,
        kind='capture_edit',
        label='Shifted capture time by 60 minutes',
        created_at='2026-11-20T10:00:00Z',
        n_media=40,
        undone=False,
        state=None,
        state_label=None,
    )

    op_id: str
    kind: str = Field(description='The operation kind, as recorded.')
    label: str = Field(description='The served sentence.')
    created_at: str
    n_media: int
    undone: bool
    state: Literal['writing', 'interrupted'] | None = Field(
        description='Null when the act finished. `writing`: it is still being made, and undo is '
        'refused (409). `interrupted`: its job died part way; `n_media` counts what was written '
        'so far (0 when the act records its count at the end) and undo withdraws it.'
    )
    state_label: str | None = Field(description='The words for `state`; null with it.')


class OperationsQuery(PageQuery):
    """`GET {L}/operations`: the page query and what narrows the list."""

    model_config = example(cursor=None, limit=100, kinds=['trash', 'annotate'], mine=False)

    kinds: list[str] | None = Field(
        default=None,
        description='Only these operation kinds (repeat the parameter); every listed kind when '
        'absent. An unknown kind is refused (422).',
    )
    mine: bool = Field(
        default=False,
        description='Only the operations the caller wrote a change for; refused (400) for a '
        'caller that is not a signed-in person.',
    )

    @field_validator('kinds')
    @classmethod
    def _known_kinds(cls, kinds: list[str] | None) -> list[str] | None:
        unknown = sorted(set(kinds or ()) - set(LISTED_OPERATION_KINDS))
        if unknown:
            msg = f'unknown operation kind: {", ".join(unknown)}'
            raise ValueError(msg)
        return kinds


class LibraryOperations(CountedPage):
    model_config = page_example(
        operations=[sample(OperationRow)],
        undo_note='Undoing an older step keeps later changes to the same photos.',
        kind_options=[sample(LabelledChoice)],
    )

    operations: list[OperationRow] = Field(description='Newest first.')
    undo_note: str = Field(description='What an undo of any row leaves alone, as served.')
    kind_options: list[LabelledChoice] = Field(
        description='Every kind `kinds` takes, with the words to show for it.'
    )


class OperationDetail(OperationRow):
    """One operation with a page of the photos it touched."""

    model_config = example(
        **sample(OperationRow),
        photos=[sample(PhotoTile)],
        next_cursor=None,
    )

    photos: list[PhotoTile] = Field(
        description='A page of the photos the operation touched, by photo key, each as a grid '
        'tile; a photo erased since is left out. The detail serves no face score.'
    )
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


WIRE_MODELS = collect_wire_models(__name__, globals())
