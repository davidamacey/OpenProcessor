"""Wire models of a photo's plate readings: ``GET``, ``PUT``, ``DELETE`` and ``POST`` of
``{L}/photos/{image_id}/plate_text``.

A reading is the text read on a box (a plate) lying on a vehicle of the photo, in the photo's
coordinates. The people a library serves see and edit them like any other text of their photos; a share
carries them only when its own switch is on (`include_plate_text`). Every route refuses with 400
`plate_text_off` while the library's effective mode is `off`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from src.schemas.curation.library_organise import (
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.wire_base import StoredText


Agreement = Literal['agree', 'disagree', 'single']
Source = Literal['machine', 'person']
Tier = Literal['confident', 'partial', 'none']

IMAGE_ID = '3fa85f6457174562b3fc2c963f66afa6'
VEHICLE_ITEM = '7c0e5d1a3b524c8e9a416d2f8b0c3e17'


class PlateTextReading(LibraryResponse):
    """One plate reading: where the plate is, what it says and how sure the readers are."""

    model_config = example(
        vehicle_item=VEHICLE_ITEM,
        box_id='b1',
        bbox_norm=[0.42, 0.55, 0.61, 0.63],
        text='AB-123-CD',
        tier='partial',
        agreement='disagree',
        texts={'line_reader': 'AB-123-CD', 'ocr': 'A8-123-CD'},
        reader='line_reader',
        source='machine',
    )

    vehicle_item: str = Field(
        description='The vehicle the plate lies on. A box id is unique only inside its vehicle, so '
        'the edit routes take this too.'
    )
    box_id: str
    bbox_norm: list[float] = Field(
        min_length=4, max_length=4, description='[x1, y1, x2, y2] normalized 0..1 in the photo.'
    )
    text: str = Field(description='The reading to show: plain text, never markup.')
    tier: Tier | None = Field(description='How sure the reading is; null when it was typed.')
    agreement: Agreement = Field(
        description='`agree`: both readers read the same text. `disagree`: they differ, `texts` '
        'holds both. `single`: one reader read it, or a person typed it.'
    )
    texts: dict[str, str] | None = Field(
        description="Each reader's text, by reader id, when `agreement` is `disagree`; else null."
    )
    reader: str | None = Field(description='The reader of `text`; null when a person typed it.')
    source: Source = Field(description='`person` once a person typed or corrected the text.')

    @model_validator(mode='after')
    def _both_texts_when_they_disagree(self) -> PlateTextReading:
        if (self.agreement == 'disagree') != (self.texts is not None):
            raise ValueError('texts is set exactly when the readers disagree')
        return self


class PhotoPlateTextReadings(LibraryResponse):
    """The photo's readings, vehicle by vehicle in key order, boxes in reading order; bounded."""

    model_config = example(image_id=IMAGE_ID, readings=[sample(PlateTextReading)], hidden=False)

    image_id: str
    readings: list[PlateTextReading]
    hidden: bool = Field(
        default=False,
        description='True while the in-app display action of plates is `blur` or `hide`: `readings` is empty.',
    )


class PlateTextCorrection(LibraryWire):
    """``PUT {L}/photos/{image_id}/plate_text/{box_id}?vehicle_item=...``: the text a person says
    the plate holds; it is never replaced by a later automatic reading."""

    model_config = example(text='AB-123-CD')

    text: StoredText = Field(
        description='Letters and digits, with spaces, hyphens and dots; at most 16 characters '
        '(422 `text_charset` or `text_length`).'
    )


class PlateTextDraw(LibraryWire):
    """``POST {L}/photos/{image_id}/plate_text``: a plate the detector missed, drawn on the photo.
    The server finds the vehicle: the smallest vehicle of the photo the box lies inside."""

    model_config = example(bbox_norm=[0.42, 0.55, 0.61, 0.63], text='AB-123-CD')

    bbox_norm: list[float] = Field(
        min_length=4,
        max_length=4,
        description='The plate in the photo, [x1, y1, x2, y2] normalized 0..1; it must lie inside '
        'a vehicle of the photo (422 `box_outside_vehicle`).',
    )
    text: StoredText = Field(description='As in the correction.')


class PlateTextEstimate(LibraryResponse):
    """``GET {L}/plate_text/estimate``: how many photos plate reading would look at, shown before it is
    turned on."""

    model_config = example(
        photos=1204,
        sentence='1,204 photos hold a vehicle large enough to read a plate. Reading runs in the '
        'background and your photos stay usable meanwhile.',
    )

    photos: int = Field(
        ge=0,
        description='Photos of the library holding a vehicle large enough for a plate to be read: the '
        'photos the reading pass would search.',
    )
    sentence: str = Field(description='The count in a sentence, as the screen shows it.')


class PlateTextPurge(LibraryResponse):
    """``POST {L}/plate_text/purge``: the job that removes every stored plate reading."""

    model_config = example(job_id='5c1e6f0a-7a1d-4f55-a4c0-0e9a8f3f2d11')

    job_id: str = Field(description='The job removing the readings; poll it with the jobs routes.')


class PlateReadingErrorDetail(LibraryResponse):
    """The `detail` of a refusal of the plate routes."""

    model_config = example(error='plate_text_off', message='Plate reading is off.')

    error: Literal[
        'plate_text_off',
        'text_charset',
        'text_length',
        'box_outside_vehicle',
        'reading_not_found',
        'vehicle_not_found',
        'plate_text_still_on',
        'job_busy',
    ]
    message: str


WIRE_MODELS = collect_wire_models(__name__, globals())
