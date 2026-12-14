"""The wire models of the privacy display: the boxes a surface draws over, and a video's redaction track."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation.library_organise import LibraryResponse, sample
from src.schemas.curation.privacy_display import WIRE_MODELS, RedactBox, RedactSpan, VideoRedaction


MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)


def test_the_file_holds_the_models_of_the_plan() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == {
        'RedactBox',
        'PictureRedaction',
        'RedactSpan',
        'VideoRedactionQuery',
        'VideoRedaction',
    }


@MODELS
def test_every_model_has_an_example_that_validates(
    model: type[BaseModel],
) -> None:  # smoke: the model's own validation raises on an example it does not take
    model.model_validate(sample(model))


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**sample(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    assert set(sample(model)) == set(model.model_fields)


def test_a_redact_box_is_a_kind_a_style_and_a_normalised_box() -> None:
    box = RedactBox.model_validate(sample(RedactBox))
    assert box.kind in ('face', 'plate')
    assert box.style in ('blur', 'cover')
    assert len(box.box) == 4


@pytest.mark.parametrize('kind', ['vehicle', 'person', ''])
def test_a_kind_outside_face_and_plate_is_refused(kind: str) -> None:
    with pytest.raises(ValidationError):
        RedactBox.model_validate({**sample(RedactBox), 'kind': kind})


@pytest.mark.parametrize('style', ['hide', 'show', 'pixelate'])
def test_a_style_outside_blur_and_cover_is_refused(style: str) -> None:
    with pytest.raises(ValidationError):
        RedactBox.model_validate({**sample(RedactBox), 'style': style})


@pytest.mark.parametrize(
    'box',
    [
        [0.1, 0.1, 0.1, 0.5],
        [0.5, 0.1, 0.2, 0.5],
        [0.1, 0.5, 0.4, 0.2],
        [-0.1, 0.1, 0.4, 0.5],
        [0.1, 0.1, 1.2, 0.5],
        [0.1, 0.1, 0.4],
        [0.1, 0.1, 0.4, 0.5, 0.6],
    ],
)
def test_a_box_that_is_empty_flipped_or_outside_the_frame_is_refused(box: list[float]) -> None:
    with pytest.raises(ValidationError):
        RedactBox.model_validate({**sample(RedactBox), 'box': box})


def test_a_span_ends_after_it_starts() -> None:
    RedactSpan.model_validate(sample(RedactSpan))
    for t0, t1 in ((2.0, 2.0), (3.0, 1.0), (-1.0, 1.0)):
        with pytest.raises(ValidationError):
            RedactSpan.model_validate({**sample(RedactSpan), 't0_s': t0, 't1_s': t1})


def test_a_video_redaction_carries_the_pending_flag_and_the_next_page() -> None:
    answer = VideoRedaction.model_validate(sample(VideoRedaction))
    assert answer.interval_s > 0
    assert answer.pending is False
    assert answer.spans
    assert answer.next_from_s is None or answer.next_from_s >= 0
    pending = VideoRedaction.model_validate(
        {**sample(VideoRedaction), 'pending': True, 'spans': [], 'next_from_s': None}
    )
    assert pending.pending is True


def test_a_video_redaction_has_no_integer_key_field() -> None:
    names = {n for m in WIRE_MODELS for n in m.model_fields}
    assert not {n for n in names if n.endswith('_key')}


def test_the_library_document_holds_every_model_of_this_file() -> None:
    schemas: dict[str, Any] = json.loads(export.render_library_models_json())['components'][
        'schemas'
    ]
    assert {m.__name__ for m in WIRE_MODELS} <= set(schemas)
    assert 'src.schemas.curation.privacy_display' in export.LIBRARY_MODEL_MODULES
