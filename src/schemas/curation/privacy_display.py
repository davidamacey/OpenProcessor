"""Wire models of the privacy display: what a surface draws over a photo or a video (plan 15 sections 4.2, 4.9).

``RedactBox`` is one normalized box of a face or a plate with the style to draw (``blur`` or ``cover``; the stored
action ``hide`` is served as ``cover``). ``VideoRedaction`` is a video's redaction track for the person's own
player: time spans with a box and a style, made by the server so the player only switches elements on and off.
``pending`` says the boxes are not all there yet, so the player shows the poster and does not start. A share never
receives either: what a share sends is a burned copy. ``WIRE_MODELS`` is every model of the file; the exporter writes
them into ``contracts/openapi/library_models.json``.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from src.schemas.curation.wire_base import LibraryResponse, LibraryWire, example, sample


RedactKind = Literal['face', 'plate']
RedactStyle = Literal['blur', 'cover']


def _box_is_inside_the_frame(box: list[float]) -> None:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError('box must be x1 < x2 and y1 < y2, inside 0 to 1')


class RedactBox(LibraryResponse):
    """One box to blur or cover, in the normalized frame of the picture, already grown by the server."""

    model_config = example(kind='plate', style='blur', box=[0.41, 0.52, 0.58, 0.61])

    kind: RedactKind = Field(description='What the box covers: `face` or `plate`.')
    style: RedactStyle = Field(
        description='`blur` draws a blur over the box, `cover` an opaque fill (the stored action `hide`).'
    )
    box: list[float] = Field(
        min_length=4, max_length=4, description='Normalized x1, y1, x2, y2, inside the frame.'
    )

    @model_validator(mode='after')
    def _inside(self) -> Self:
        _box_is_inside_the_frame(self.box)
        return self


class PictureRedaction(LibraryResponse):
    """What to draw over one in-app picture that stands for a photo: the boxes of the covered faces and plates and
    whether they are all there yet. A card whose cover is a photo, or a list entry for a photo, inherits it (or
    carries one per picture in a list); under the action `show` the list is empty and `redact_pending` false."""

    model_config = example(redact=[sample(RedactBox)], redact_pending=False)

    redact: list[RedactBox] = Field(
        default_factory=list,
        description='The boxes to blur or cover over the picture while the in-app display action of faces or '
        'plates is `blur` or `hide`; empty under `show`, and for an entry with no picture.',
    )
    redact_pending: bool = Field(
        default=False,
        description='True while the analysis that finds the boxes of a covered subject has not settled: draw a '
        'placeholder instead of the picture.',
    )


class RedactSpan(LibraryResponse):
    """One box held over a stretch of a video's time."""

    model_config = example(
        kind='face', style='cover', t0_s=12.0, t1_s=14.0, box=[0.30, 0.18, 0.46, 0.44]
    )

    kind: RedactKind
    style: RedactStyle
    t0_s: float = Field(ge=0, description='Seconds into the video where the span starts.')
    t1_s: float = Field(ge=0, description='Seconds into the video where it ends (after `t0_s`).')
    box: list[float] = Field(
        min_length=4, max_length=4, description='Normalized x1, y1, x2, y2, inside the frame.'
    )

    @model_validator(mode='after')
    def _ordered_and_inside(self) -> Self:
        if self.t1_s <= self.t0_s:
            raise ValueError('t1_s must be after t0_s')
        _box_is_inside_the_frame(self.box)
        return self


class VideoRedactionQuery(LibraryWire):
    """``GET {L}/videos/{image_id}/redaction``: where to start; the page before it was answered with `next_from_s`."""

    model_config = example(from_s=0)

    from_s: float = Field(
        default=0, ge=0, description='Seconds into the video where the page starts.'
    )


class VideoRedaction(LibraryResponse):
    """``GET {L}/videos/{image_id}/redaction``: the spans a player draws while the video plays, for the subjects whose
    in-app action is not `show`; paged by `from_s`."""

    model_config = example(
        interval_s=2.0, spans=[sample(RedactSpan)], pending=False, next_from_s=None
    )

    interval_s: float = Field(gt=0, description="The video's sampling interval in seconds.")
    spans: list[RedactSpan]
    pending: bool = Field(
        description='True while the analysis that finds the boxes has not settled: the player shows the poster and '
        'does not start.'
    )
    next_from_s: float | None = Field(
        ge=0, description='Where the next page of spans starts; null when this page is the last.'
    )


# Listed by hand: ``library_organise`` (the photo tile and detail) nests ``RedactBox``, so this file cannot import its
# ``collect_wire_models`` back.
WIRE_MODELS = (RedactBox, PictureRedaction, RedactSpan, VideoRedactionQuery, VideoRedaction)
