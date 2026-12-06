"""Wire models of a photo's plate readings: ``GET``, ``PUT``, ``DELETE`` and ``POST`` of
``{L}/photos/{image_id}/identity_text``.

A reading is the text read on a box (a plate) lying on a vehicle of the photo, in the photo's
coordinates. The people a library serves see and edit them like any other text of their photos; a share
carries them only when its own switch is on (`include_plate_text`). Every route refuses with 400
`identity_text_off` while the library's effective mode is `off`.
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


Agreement = Literal['agree', 'disagree', 'single']
Source = Literal['machine', 'person']
Tier = Literal['confident', 'partial', 'none']

IMAGE_ID = '3fa85f6457174562b3fc2c963f66afa6'
VEHICLE_ITEM = '7c0e5d1a3b524c8e9a416d2f8b0c3e17'


class IdentityTextReading(LibraryResponse):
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
    def _both_texts_when_they_disagree(self) -> IdentityTextReading:
        if (self.agreement == 'disagree') != (self.texts is not None):
            raise ValueError('texts is set exactly when the readers disagree')
        return self


class PhotoIdentityTextReadings(LibraryResponse):
    """The photo's readings, vehicle by vehicle in key order, boxes in reading order; bounded."""

    model_config = example(image_id=IMAGE_ID, readings=[sample(IdentityTextReading)])

    image_id: str
    readings: list[IdentityTextReading]


class IdentityTextCorrection(LibraryWire):
    """``PUT {L}/photos/{image_id}/identity_text/{box_id}?vehicle_item=...``: the text a person says
    the plate holds; it is never replaced by a later automatic reading."""

    model_config = example(text='AB-123-CD')

    text: str = Field(
        description='Letters and digits, with spaces, hyphens and dots; at most 16 characters '
        '(422 `text_charset` or `text_length`).'
    )


class IdentityTextDraw(LibraryWire):
    """``POST {L}/photos/{image_id}/identity_text``: a plate the detector missed, drawn on a vehicle."""

    model_config = example(
        vehicle_item=VEHICLE_ITEM, bbox_norm=[0.42, 0.55, 0.61, 0.63], text='AB-123-CD'
    )

    vehicle_item: str
    bbox_norm: list[float] = Field(
        min_length=4,
        max_length=4,
        description='The plate in the photo, [x1, y1, x2, y2] normalized 0..1; it must lie inside '
        'the vehicle (422 `box_outside_vehicle`).',
    )
    text: str = Field(description='As in the correction.')


class PlateReadingErrorDetail(LibraryResponse):
    """The `detail` of a refusal of the plate routes."""

    model_config = example(error='identity_text_off', message='Plate reading is off.')

    error: Literal[
        'identity_text_off',
        'text_charset',
        'text_length',
        'box_outside_vehicle',
        'reading_not_found',
        'vehicle_not_found',
    ]
    message: str


WIRE_MODELS = collect_wire_models(__name__, globals())
