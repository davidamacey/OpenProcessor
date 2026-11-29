"""The words served for ids: every id has a display name a person can read."""

from __future__ import annotations

import pytest

from src.config.settings import TritonModelConfig
from src.domain.display_names import (
    availability_words,
    class_display_name,
    docs_count_note,
    encoder_display_name,
    endpoint_display_name,
    humanize_id,
    licence_label,
    model_display_name,
    smaller_sizes_label,
)


@pytest.mark.parametrize(
    ('identifier', 'words'),
    [
        ('dining_table', 'Dining table'),
        ('tv', 'TV'),
        ('local-vlm', 'Local VLM'),
        ('generic_item_v1', 'Generic item v1'),
        ('', ''),
    ],
)
def test_humanize_id(identifier: str, words: str) -> None:
    assert humanize_id(identifier) == words


def test_a_class_keeps_its_id_and_gets_words() -> None:
    assert class_display_name('potted_plant') == 'Potted plant'
    assert class_display_name('tv') == 'TV'


@pytest.mark.parametrize('typed', ['Toyota Corolla', 'iPhone 15'])
def test_a_class_a_person_named_with_capitals_is_shown_as_typed(typed: str) -> None:
    assert class_display_name(typed) == typed


def test_shipped_models_have_their_own_names_and_others_are_spelt_out() -> None:
    assert model_display_name('yolov11_small_trt_end2end') == 'YOLO11 small'
    assert model_display_name('my_trained_model') == 'My trained model'


def test_the_models_the_settings_name_have_their_own_names() -> None:
    assert model_display_name(TritonModelConfig.PE_IMAGE_MODEL) == 'Perception Encoder (photos)'
    assert (
        model_display_name(TritonModelConfig.PE_CROP_MODEL) == 'Perception Encoder (object crops)'
    )
    assert model_display_name(TritonModelConfig.FACE_DETECT_MODEL) == 'SCRFD face detector'
    assert model_display_name(TritonModelConfig.ARCFACE_MODEL) == 'ArcFace face encoder'
    assert model_display_name(TritonModelConfig.OCR_REC_MODEL) == 'PaddleOCR text reader'
    assert model_display_name(TritonModelConfig.CLIP_TEXT_MODEL) == 'MobileCLIP2 S2 (text)'
    assert encoder_display_name('arcface_w600k_r50') == 'ArcFace (faces)'


def test_encoder_name_says_which_version() -> None:
    assert (
        encoder_display_name('pe_core_l14_336', 1)
        == 'Perception Encoder (whole photos, 336 px), version 1'
    )
    assert encoder_display_name('mobileclip2_s2') == 'MobileCLIP2 S2'


def test_a_licence_that_points_at_a_file_is_named() -> None:
    assert 'ATTRIBUTION' not in licence_label('mobileclip2_s2', 'see ATTRIBUTION.md')
    assert licence_label('pe_core_l14_336', 'Apache-2.0') == 'Apache-2.0'


def test_the_built_in_endpoint_is_not_called_env() -> None:
    assert endpoint_display_name('env', built_in=True) == 'Built-in VLM'
    assert endpoint_display_name('local-vlm', built_in=False) == 'Local VLM'


@pytest.mark.parametrize(
    ('status', 'words'),
    [
        ('pending', 'Not built yet'),
        ('failed', 'Not counted after a failed build'),
        ('retired', 'Not counted, space retired'),
        ('building', 'Count unavailable right now'),
        ('ready', 'Count unavailable right now'),
    ],
)
def test_a_space_with_no_count_says_why(status: str, words: str) -> None:
    assert docs_count_note(status) == words


def test_smaller_sizes_are_listed_or_the_lack_is_said() -> None:
    assert smaller_sizes_label([512, 256]) == '512, 256'
    assert smaller_sizes_label([]) == 'None, one size only'


@pytest.mark.parametrize(
    ('available', 'reason', 'words'),
    [
        (True, None, 'Available'),
        (False, 'no ready engine for this model', 'No ready engine for this model'),
        (False, 'The model has no ready engine', 'The model has no ready engine'),
        (False, '', 'Not available'),
        (False, None, 'Not available'),
    ],
)
def test_availability_is_a_sentence_that_starts_with_a_capital(
    available: bool, reason: str | None, words: str
) -> None:
    assert availability_words(available=available, reason=reason) == words
