"""What an iPhone reads in a photo, as the server keeps and serves it (chapter 17, INTERFACE sections 4 and 7).

A hint is a second opinion, never a source: it is stored beside the server's own values and labeled with its
device and model. The payload of each kind is typed here once, for the request that stores it
(``phone.HintItem``) and for the photo's detail that serves it (``PhotoHint``).

The module imports only ``wire_base`` because ``library_organise`` nests ``PhotoHint`` in ``PhotoDetail``; the
models that need ``library_organise`` are in ``phone``. The payload is one of three shapes told apart by
``kind`` through ``check_hint``, a model validator
(https://docs.pydantic.dev/latest/concepts/validators/#model-validators); a score's range is the
framework's: ``overallScore`` of ``CalculateImageAestheticsScoresRequest`` is -1 to 1 and the face capture
quality of ``DetectFaceCaptureQualityRequest`` is 0 to 1 (Apple's Vision documentation and WWDC24 session
10163).
"""

from __future__ import annotations

import math
from typing import Annotated, Final, Self

from pydantic import Field, StringConstraints, model_validator

from src.domain import phone_words
from src.schemas.curation.wire_base import LibraryResponse, LibraryWire, StoredText, example, sample


Unit = Annotated[float, Field(ge=0.0, le=1.0)]
Box = Annotated[list[Unit], Field(min_length=4, max_length=4)]

MAX_TEXT_LINES: Final = 200
MAX_LABELS: Final = 30
# 200 lines with boxes need about 16 KB; B17's table check must allow the same bound.
MAX_HINT_PAYLOAD_BYTES: Final = 32_768
SCORE_RANGES: Final[dict[str, tuple[float, float]]] = {
    'quality': (0.0, 1.0),
    'aesthetics': (-1.0, 1.0),
}


class TextHintLine(LibraryWire):
    """One line of text the phone read, with its box (normalized ``x1, y1, x2, y2``)."""

    model_config = example(text='Rua Augusta', box=[0.12, 0.4, 0.48, 0.46], confidence=0.97)

    text: Annotated[StoredText, StringConstraints(min_length=1, max_length=200)]
    box: Box
    confidence: Unit


class TextHintPayload(LibraryWire):
    model_config = example(lines=[sample(TextHintLine)])

    lines: list[TextHintLine] = Field(max_length=MAX_TEXT_LINES)


class LabelHint(LibraryWire):
    model_config = example(label='beach', confidence=0.93)

    label: Annotated[StoredText, StringConstraints(min_length=1, max_length=100)]
    confidence: Unit


class LabelsHintPayload(LibraryWire):
    model_config = example(labels=[sample(LabelHint)])

    labels: list[LabelHint] = Field(max_length=MAX_LABELS)


class ScoreHintPayload(LibraryWire):
    """One number the framework named: the capture quality or the aesthetics score."""

    model_config = example(name='overallScore', value=0.42)

    name: Annotated[StoredText, StringConstraints(min_length=1, max_length=60)] = Field(
        description="The framework's own name for the number."
    )
    value: float


HintPayload = TextHintPayload | LabelsHintPayload | ScoreHintPayload

_PAYLOAD_OF: Final[dict[str, type]] = {
    'text': TextHintPayload,
    'labels': LabelsHintPayload,
    'quality': ScoreHintPayload,
    'aesthetics': ScoreHintPayload,
}


def check_hint(kind: phone_words.HintKind, payload: HintPayload) -> None:
    """Refuse a payload of the wrong shape for ``kind``, a score outside the framework's range, a box
    that is not ``x1 < x2, y1 < y2`` and a payload the table cannot hold (32 KB)."""
    if not isinstance(payload, _PAYLOAD_OF[kind]):
        raise ValueError(f'a {kind} hint carries a {_PAYLOAD_OF[kind].__name__}')
    if isinstance(payload, ScoreHintPayload):
        low, high = SCORE_RANGES[kind]
        if not (math.isfinite(payload.value) and low <= payload.value <= high):
            raise ValueError(f'a {kind} score is from {low} to {high}')
    if isinstance(payload, TextHintPayload):
        for line in payload.lines:
            x1, y1, x2, y2 = line.box
            if x1 >= x2 or y1 >= y2:
                raise ValueError('a text box is x1, y1, x2, y2 with x1 < x2 and y1 < y2')
    if len(payload.model_dump_json().encode()) > MAX_HINT_PAYLOAD_BYTES:
        raise ValueError(f'a hint payload is at most {MAX_HINT_PAYLOAD_BYTES} bytes')


class PhotoHint(LibraryResponse):
    """A hint of a photo's detail: served after the server's own values and never merged into them."""

    model_config = example(
        kind='labels',
        label=phone_words.HINT_KIND_WORDS['labels'],
        device="Anna's iPhone",
        model='Vision, iOS 26.1',
        at='2026-12-01T10:12:00Z',
        payload=sample(LabelsHintPayload),
    )

    kind: phone_words.HintKind
    label: str = Field(description='Served words for the kind, e.g. "Labels from your iPhone".')
    device: str | None = Field(description='The phone that sent it; null when that phone is gone.')
    model: str = Field(description='The framework and OS version that made it.')
    at: str = Field(description='When the server stored it (UTC).')
    payload: HintPayload

    @model_validator(mode='after')
    def _payload_fits_kind(self) -> Self:
        check_hint(self.kind, self.payload)
        return self
