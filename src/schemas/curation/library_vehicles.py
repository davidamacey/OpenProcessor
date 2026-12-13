"""Wire models of the library's vehicles: the people's own photos grouped by the plate text read in them.

One vehicle is one plate text after the search's fold (``ABC-123`` and ``ABC123`` are one), so the
list works like the People list: a count, the first and last day seen, a cover photo and a detail. It
is grouping of the person's own photos by the text in them; nothing is looked up outside the library.
Every route refuses with 400 `plate_text_off` while the library's effective mode is `off`. A share
never serves these routes; its plate text is only the field of a photo, through the share's own switch.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.curation.library_organise import (
    DEFAULT_PAGE,
    MAX_PAGE,
    LibraryResponse,
    LibraryWire,
    PhotoTile,
    PlateMatch,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.library_photo_plate_text import PlateTextReading
from src.schemas.curation.privacy_display import PictureRedaction


VehicleSort = Literal['count', 'last_seen']

VEHICLE_ID = 'AB123CD'
IMAGE_ID = '3fa85f6457174562b3fc2c963f66afa6'


class VehiclesQuery(LibraryWire):
    """``GET {L}/vehicles``."""

    model_config = example(q='AB12', match='fragment', sort='count', limit=50)

    q: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description='A plate text to find, matched as `match` says; `ABC-123` and `ABC123` are one. Under 3 '
        'letters or digits a fragment is refused (400 `text_too_short`).',
    )
    match: PlateMatch = Field(
        default='exact',
        description='`exact`, `fragment` (3 characters or more) or `fuzzy` (up to 2 wrong characters, 3 to 12 characters).',
    )
    sort: VehicleSort = Field(
        default='count',
        description='`count`: most photos first. `last_seen`: seen most recently first.',
    )
    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=DEFAULT_PAGE, ge=1, le=MAX_PAGE)


class Vehicle(PictureRedaction):
    """One vehicle: a plate text and the photos it is read in."""

    model_config = example(
        vehicle_id=VEHICLE_ID,
        text='AB-123-CD',
        photo_count=14,
        first_seen='2019-06-14T18:22:05',
        last_seen='2024-03-02T09:10:00',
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
    photo_count: int = Field(ge=1, description='Photos of the library that hold the plate.')
    first_seen: str | None = Field(
        description='Local time of the earliest dated photo; null when none is dated.'
    )
    last_seen: str | None = Field(
        description='Local time of the latest dated photo; null when none is dated.'
    )
    cover_image_id: str = Field(
        description='The photo with the clearest reading: a person typed it, else both readers agree, '
        "else the readers' own tier; ties go to the newest photo."
    )
    cover_thumbnail_url: str


class VehiclePage(LibraryResponse):
    """``GET {L}/vehicles``: one page of vehicles in the asked order, ties by plate text."""

    model_config = example(vehicles=[sample(Vehicle)], next_cursor=None)

    vehicles: list[Vehicle]
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


class VehiclePhoto(LibraryResponse):
    """One photo of a vehicle with the reading of the plate in it."""

    model_config = example(tile=sample(PhotoTile), readings=[sample(PlateTextReading)])

    tile: PhotoTile
    readings: list[PlateTextReading] = Field(
        description="The vehicle's readings in this photo (one per plate box, usually one), each with its "
        'box in the photo.'
    )


class VehiclePhotos(LibraryResponse):
    """``GET {L}/vehicles/{vehicle_id}/photos``: the photos holding the plate, newest first, paged."""

    model_config = example(vehicle_id=VEHICLE_ID, photos=[sample(VehiclePhoto)], next_cursor=None)

    vehicle_id: str
    photos: list[VehiclePhoto]
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null at the end.'
    )


class VehiclePhotosQuery(LibraryWire):
    """The paging query of ``GET {L}/vehicles/{vehicle_id}/photos``."""

    model_config = example(limit=100)

    cursor: str | None = Field(default=None, description='The `next_cursor` of the previous page.')
    limit: int = Field(default=DEFAULT_PAGE, ge=1, le=MAX_PAGE)


WIRE_MODELS = collect_wire_models(__name__, globals())
