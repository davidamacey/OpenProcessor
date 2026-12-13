"""Wire models of the library's vehicles: the people's own photos and videos grouped by the plate text read in them.

One vehicle is one plate text after the search's fold (``ABC-123`` and ``ABC123`` are one), and two different plates
stay two vehicles even when they look alike (``AB0123`` and ``ABD123``): a look-alike only helps a search find both.
The list works like the People list: counts, the first and last day seen, a cover and a detail; the analyst reads one
vehicle through its sightings (a photo or a video, newest first), a map, the plates seen with it and the plates seen
near it. Everything is the person's own library; nothing is looked up outside. Every route refuses with 400
`plate_text_off` while the library's effective mode is `off`. A share never serves these routes; its plate text is only
the field of a photo, through the share's own switch.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    DEFAULT_PAGE,
    MAX_PAGE,
    PlateMatch,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.library_photo_plate_text import PlateTextReading
from src.schemas.curation.privacy_display import PictureRedaction
from src.schemas.curation.views import SortOption
from src.schemas.curation.wire_base import LibraryResponse, LibraryWire


VehicleSort = Literal['plate', 'count', 'last_seen', 'first_seen', 'confidence', 'closest']
Clearness = Literal['typed', 'both_readers', 'confident', 'partial']
SightingKind = Literal['photo', 'video']
SightingOrder = Literal['newest', 'oldest']

VEHICLE_ID = 'AB123CD'
IMAGE_ID = '3fa85f6457174562b3fc2c963f66afa6'
CROP_ID = '7c0e5d1a3b524c8e9a416d2f8b0c3e17'
MAX_WINDOW_S = 600
MAX_RADIUS_M = 2000


class VehiclesQuery(LibraryWire):
    """``GET {L}/vehicles``."""

    model_config = example(q='AB12', match='fragment', sort='count', limit=50)

    q: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description='A plate text to find, matched as `match` says; `ABC-123` and `ABC123` are one, and a letter '
        'that looks like a digit (O and 0, I and 1, B and 8, ...) finds both. Under 3 letters or digits a fragment '
        'is refused (400 `text_too_short`); a search that names more than 200 vehicles is refused (400 '
        '`plate_text_too_many`).',
    )
    match: PlateMatch = Field(
        default='exact',
        description='`exact`, `fragment` (3 characters or more) or `fuzzy` (up to 2 wrong characters, 3 to 12 characters).',
    )
    sort: VehicleSort = Field(
        default='plate',
        description='`plate`: by plate text, the exact match first. With `q` also `count` (most sightings first), '
        '`last_seen` (newest first), `first_seen` (oldest first) and `confidence` (clearest reading first); `closest` '
        'only with `match=fuzzy` (nearest plate first). Without `q` only `plate` is served (400 '
        '`vehicle_sort_needs_search` otherwise): the list says which sorts it allows in `sort_options`.',
    )
    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=DEFAULT_PAGE, ge=1, le=MAX_PAGE)


class Vehicle(PictureRedaction):
    """One vehicle: a plate text and where it was read."""

    model_config = example(
        vehicle_id=VEHICLE_ID,
        text='AB-123-CD',
        sighting_count=16,
        photo_count=14,
        video_count=2,
        first_seen='2019-06-14T18:22:05',
        last_seen='2024-03-02T09:10:00',
        clearness='both_readers',
        has_places=True,
        cover_kind='photo',
        cover_image_id=IMAGE_ID,
        cover_thumbnail_url=f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
        redact=[],
        redact_pending=False,
    )

    vehicle_id: str = Field(
        description='The plate text folded as the search folds it (upper case letters and digits): the id of '
        'the detail routes.'
    )
    text: str = Field(
        description='The clearest reading of it as read or typed: plain text, never markup.'
    )
    sighting_count: int = Field(
        ge=1,
        description='Times the plate was read: plate boxes in photos and plates read in videos.',
    )
    photo_count: int = Field(ge=0, description='Photos of the library that hold the plate.')
    video_count: int = Field(ge=0, description='Videos of the library that hold the plate.')
    first_seen: str | None = Field(
        description='Local time of the earliest dated photo or video; null when none is dated.'
    )
    last_seen: str | None = Field(
        description='Local time of the latest dated photo or video; null when none is dated.'
    )
    clearness: Clearness = Field(
        description='How sure the best reading is: `typed` (a person typed it), `both_readers` (the two readers '
        'agree), `confident` or `partial`.'
    )
    has_places: bool = Field(
        description='Whether any sighting has a position (the map and the nearby list have data).'
    )
    cover_kind: SightingKind = Field(description='Whether the cover is a photo or a video.')
    cover_image_id: str = Field(
        description='The photo or video with the clearest reading: a person typed it, else both readers agree, '
        "else the readers' own tier; ties go to the newest."
    )
    cover_thumbnail_url: str


class VehiclePage(LibraryResponse):
    """``GET {L}/vehicles``: one page of vehicles in the asked order, ties by plate text."""

    model_config = example(
        vehicles=[sample(Vehicle)],
        sort_options=[{'id': 'plate', 'label': 'Plate'}],
        next_cursor=None,
    )

    vehicles: list[Vehicle]
    sort_options: list[SortOption] = Field(
        description='The sorts this list allows as `{id, label}`, in the order to offer them: only `plate` without '
        '`q`; with `q` also the aggregate sorts, and `closest` for a fuzzy search. `id` is what `sort` takes.'
    )
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


class SightingPlace(LibraryResponse):
    """Where a sighting was: a photo's position, or where the camera was when the video saw the vehicle."""

    model_config = example(lat=38.6916, lon=-9.2160)

    lat: float
    lon: float


class SightingOpen(LibraryResponse):
    """What to open for a sighting: the photo or video and, for a video, the second to seek to."""

    model_config = example(image_id=IMAGE_ID, t=4.2)

    image_id: str
    t: float | None = Field(description='Seconds from the start of a video; null for a photo.')


class VehicleSighting(PictureRedaction):
    """One time the plate was read, in a photo or in a video. `redact` and `redact_pending` are what the in-app
    display action draws over `thumbnail_url`: the photo, the kept still of the frame, or the video's poster."""

    model_config = example(
        sighting_id=f'p.{CROP_ID}.b1',
        kind='photo',
        image_id=IMAGE_ID,
        thumbnail_url=f'/curation/projects/holiday/images/{IMAGE_ID}/thumbnail',
        box=[0.42, 0.55, 0.61, 0.63],
        seen_at='2024-03-02T09:10:00',
        seen_utc='2024-03-02T08:10:00',
        video_t_s=None,
        video_end_s=None,
        place=sample(SightingPlace),
        reading=sample(PlateTextReading),
        open=sample(SightingOpen),
        redact=[],
        redact_pending=False,
    )

    sighting_id: str = Field(
        description='`p.<item id>.<box id>` for a photo, `v.<image id>.<track number>` for a video: built from public '
        'ids only.'
    )
    kind: SightingKind
    image_id: str
    thumbnail_url: str = Field(
        description='The photo or video thumbnail, or for a video the kept still the plate was read on.'
    )
    box: list[float] = Field(
        min_length=4,
        max_length=4,
        description='[x1, y1, x2, y2] normalized 0..1 on the picture the thumbnail shows.',
    )
    seen_at: str | None = Field(
        description='Local time of the library; null when the sighting has no clock.'
    )
    seen_utc: str | None = Field(description='UTC time; null when the sighting has no clock.')
    video_t_s: float | None = Field(
        description='The second the vehicle came into view; null for a photo.'
    )
    video_end_s: float | None = Field(description='The second it left the view; null for a photo.')
    place: SightingPlace | None = Field(
        description='Null when the sighting has no position or positions are not served.'
    )
    reading: PlateTextReading = Field(
        description='What was read. For a video `vehicle_item` is the video image id and `box_id` is `t<track number>`; '
        'a video reading is not editable.'
    )
    open: SightingOpen


class VehicleSightings(LibraryResponse):
    """``GET {L}/vehicles/{vehicle_id}/sightings``: the sightings, newest or oldest first, paged."""

    model_config = example(
        vehicle_id=VEHICLE_ID, sightings=[sample(VehicleSighting)], next_cursor=None
    )

    vehicle_id: str
    sightings: list[VehicleSighting]
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


class VehicleSightingsQuery(LibraryWire):
    """The query of ``GET {L}/vehicles/{vehicle_id}/sightings``."""

    model_config = example(order='newest', limit=50)

    order: SightingOrder = 'newest'
    from_utc: dt.datetime | None = Field(
        default=None,
        alias='from',
        description='Only sightings at or after this UTC time. A vehicle with more than 20,000 sightings is refused '
        '(400 `vehicle_too_many_sightings`) until `from` and `to` narrow it.',
    )
    to_utc: dt.datetime | None = Field(
        default=None, alias='to', description='Only sightings at or before this UTC time.'
    )
    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=DEFAULT_PAGE, ge=1, le=MAX_PAGE)


class MapPoint(LibraryResponse):
    """One positioned sighting."""

    model_config = example(
        lat=38.6916,
        lon=-9.2160,
        seen_utc='2024-03-02T08:10:00',
        sighting_id=f'p.{CROP_ID}.b1',
        open=sample(SightingOpen),
    )

    lat: float
    lon: float
    seen_utc: str | None
    sighting_id: str
    open: SightingOpen = Field(
        description='What pressing the point opens: the same as the sighting of `sighting_id`.'
    )


class VehicleMap(LibraryResponse):
    """``GET {L}/vehicles/{vehicle_id}/map``: the positioned sightings in time order as drives."""

    model_config = example(
        vehicle_id=VEHICLE_ID, segments=[[sample(MapPoint)]], thinned=False, note=None
    )

    vehicle_id: str
    segments: list[list[MapPoint]] = Field(
        description='Runs of sightings in time order; a gap over 30 minutes starts a new run. At most 2,000 points in all.'
    )
    thinned: bool = Field(description='Whether points were left out to stay within 2,000.')
    note: str | None = Field(
        description='A served sentence when the map is empty because positions are not served.'
    )


class VehicleMapQuery(LibraryWire):
    """The query of ``GET {L}/vehicles/{vehicle_id}/map``."""

    model_config = example()

    from_utc: dt.datetime | None = Field(default=None, alias='from', description='UTC time.')
    to_utc: dt.datetime | None = Field(default=None, alias='to', description='UTC time.')


class TogetherVehicle(LibraryResponse):
    """A plate seen together with the vehicle."""

    model_config = example(
        vehicle_id='XY987ZW',
        text='XY-987-ZW',
        together_count=3,
        last_together='2024-03-02T08:10:00',
    )

    vehicle_id: str
    text: str
    together_count: int = Field(
        ge=1, description='Sightings of the vehicle it shared a photo or a moment of a video with.'
    )
    last_together: str | None = Field(description='UTC time of the latest.')


class VehicleTogether(LibraryResponse):
    """``GET {L}/vehicles/{vehicle_id}/together``: plates in the same photo, or in the same video at the same time."""

    model_config = example(
        vehicle_id=VEHICLE_ID, vehicles=[sample(TogetherVehicle)], next_cursor=None
    )

    vehicle_id: str
    vehicles: list[TogetherVehicle]
    next_cursor: str | None


class VehicleTogetherQuery(LibraryWire):
    """The query of ``GET {L}/vehicles/{vehicle_id}/together``."""

    model_config = example(window_s=60, limit=50)

    window_s: int = Field(
        default=60,
        ge=1,
        le=MAX_WINDOW_S,
        description='Seconds two vehicles of one video may be apart.',
    )
    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=DEFAULT_PAGE, ge=1, le=MAX_PAGE)


class NearbyVehicle(LibraryResponse):
    """A plate seen near the vehicle's places."""

    model_config = example(vehicle_id='XY987ZW', text='XY-987-ZW', shared_places=2, nearest_m=35)

    vehicle_id: str
    text: str
    shared_places: int = Field(
        ge=1, description="How many of the vehicle's places it was also seen at."
    )
    nearest_m: int = Field(ge=0, description='The closest it came to one of them, in metres.')


class VehicleNearby(LibraryResponse):
    """``GET {L}/vehicles/{vehicle_id}/nearby``: plates seen where the vehicle was seen."""

    model_config = example(
        vehicle_id=VEHICLE_ID, vehicles=[sample(NearbyVehicle)], next_cursor=None
    )

    vehicle_id: str
    vehicles: list[NearbyVehicle]
    next_cursor: str | None


class VehicleNearbyQuery(LibraryWire):
    """The query of ``GET {L}/vehicles/{vehicle_id}/nearby``."""

    model_config = example(radius_m=100, limit=50)

    radius_m: int = Field(
        default=100, ge=1, le=MAX_RADIUS_M, description='Metres around each place.'
    )
    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=DEFAULT_PAGE, ge=1, le=MAX_PAGE)


WIRE_MODELS = collect_wire_models(__name__, globals())
