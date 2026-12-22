"""Pins for ``DetectionProfile``.

See ``docs/design/curation_design_rationale.md`` §2.3.
"""

from __future__ import annotations

import dataclasses
import re

import pytest
from _region_profile_fixture import EXAMPLE_LICENSE_PLATE_PROFILE

from src.config import DetectionProfile
from src.config.env import EnvError


def test_requires_a_name_only() -> None:
    profile = DetectionProfile(name='license_plate')
    assert profile.name == 'license_plate'


def test_defaults_match_reference_constants() -> None:
    profile = DetectionProfile(name='license_plate')
    assert profile.input_size == 640
    assert profile.confidence_floor == 0.4
    assert profile.letterbox_fill == (114, 114, 114)
    assert profile.batch_limit == 16
    assert profile.segmenter_name == 'sam3'
    assert profile.segmenter_version == '1'


def test_max_regions_per_item_defaults_to_1() -> None:
    """Multi-box is opt-in per profile, never silently on. The field is
    named ``max_regions_per_item`` with default 1 -- a profile that never sets it reproduces today's single-region
    behaviour exactly."""
    profile = DetectionProfile(name='license_plate')
    assert profile.max_regions_per_item == 1
    assert not hasattr(profile, 'region_max_candidates')


def test_text_pattern_is_a_plain_str_not_compiled() -> None:
    """A frozen dataclass holding a compiled re.Pattern is not cleanly
    serializable and breaks equality in tests — text_pattern must stay a
    str; consumers compile it once at module scope.
    """
    profile = DetectionProfile(name='license_plate')
    assert isinstance(profile.text_pattern, str)
    # Sanity: it is still a usable regex once compiled by the consumer.
    compiled = re.compile(profile.text_pattern)
    assert compiled.match('AB1234')


def test_is_frozen() -> None:
    profile = DetectionProfile(name='license_plate')
    with pytest.raises(dataclasses.FrozenInstanceError):
        profile.__setattr__('name', 'mutated')


def test_ocr_rec_model_defaults_to_the_recogniser_the_engine_runs() -> None:
    """The default names the model the engine's ``ocr`` branch calls; GET /curation/models/status
    queries the frame engine by this name."""
    profile = DetectionProfile(name='license_plate')
    assert profile.ocr_rec_model == 'paddleocr_rec_trt_uint8'


def test_from_env_overrides_every_field(monkeypatch) -> None:
    from dataclasses import fields

    env_values = {
        'NAME': 'env_region',
        'DETECTOR_MODEL': 'env_detector',
        'DETECTOR_VERSION': '2',
        'INPUT_SIZE': '512',
        'CONFIDENCE_FLOOR': '0.55',
        'BATCH_LIMIT': '32',
        'LETTERBOX_FILL': '10,20,30',
        'TEXT_HINT_ASPECT_MIN': '1.1',
        'TEXT_HINT_ASPECT_MAX': '5.5',
        'TEXT_HINT_REC_FLOOR': '0.65',
        'TEXT_HINT_LEN_MIN': '3',
        'TEXT_HINT_LEN_MAX': '12',
        'TEXT_HINT_ENABLED': 'false',
        'TEXT_HINT_REQUIRE_LETTERS_AND_DIGITS': 'true',
        'AUTO_CONFIRM_ASPECT': '0.25,4.5',
        'AUTO_CONFIRM_AREA_FRAC': '0.01,0.75',
        'TEXT_PATTERN': r'[0-9]{3,}',
        'SEGMENTER_NAME': 'env_segmenter',
        'SEGMENTER_VERSION': '3',
        'HUMAN_DETECTOR_NAME': 'env_human',
        'HUMAN_DETECTOR_VERSION': '4',
        'OCR_REC_MODEL': 'env_ocr_rec',
        'OCR_REC_VERSION': '6',
        'TEXT_RECOGNIZER': 'line_reader',
        'TEXT_LINE_READER_MODEL': 'env_line_reader',
        'TEXT_LINE_READER_VERSION': '7',
        'TEXT_READER': 'both',
        'TEXT_CROP_MARGIN': '0.02',
        'TEXT_CROP_MIN_HEIGHT': '72',
        'TEXT_MIN_HEIGHT_RATIO': '0.55',
        'TEXT_BORDER_MARGIN': '0.1',
        'TEXT_UPPERCASE': 'true',
        'TEXT_CHARSET': '[A-Z0-9]',
        'TEXT_JOIN': '-',
        'TEXT_LEN_MIN': '3',
        'TEXT_LEN_MAX': '9',
        'TEXT_STOPWORDS': 'alpha, beta',
        'TEXT_MIN_CONFIDENCE': '0.4',
        'TEXT_FORMAT': '[A-Z]{3}[0-9]{3}',
        'TEXT_PLACEHOLDERS': 'XX11, YY22',
        'TEXT_REJECT_SEQUENCES': 'true',
        'TEXT_CONFUSABLES': '{"O": "0", "I": "1"}',
        'PLATE_TEXT': 'true',
        'TEXT_CONFIDENT_CHAR_MIN': '0.95',
        'TEXT_VOTE_METHOD': 'aligned_vote',
        'TEXT_VOTE_BASIS': 'near_dup',
        'TEXT_VOTE_WINDOW_S': '8.5',
        'TEXT_VOTE_MIN_FRAMES': '3',
        'ITEM_TEXT_ENABLED': 'false',
        'ITEM_TEXT_MIN_CONFIDENCE': '0.7',
        'SEGMENTER_TEXT_PROMPT': 'env prompt',
        'SECONDARY_SHAPE_GROUPS': 'group_a,group_b',
        'PARENT_CLASSES': 'car, Bus',
        'GATE_HIT_RATE': 'true',
        'GATE_HIT_WINDOW': '30',
        'GATE_HIT_MISS_THRESHOLD': '25',
        'GATE_HIT_SAMPLE_FLOOR': '0.2',
        'ASSIGNS_CLASS': 'true',
        'LABELS_PATH': '/models/proposer/labels.txt',
        'REGION_CLASS_NAME': 'env_region_class',
        'DISPLAY_NAME': 'Env Regions',
        'DISPLAY_NAME_SINGULAR': 'Env Region',
        'REGION_NMS_IOU': '0.4',
        'MAX_REGIONS_PER_ITEM': '5',
    }
    prefix = 'OP_TEST_DETECTION_'
    for suffix, value in env_values.items():
        monkeypatch.setenv(f'{prefix}{suffix}', value)

    profile = DetectionProfile.from_env(prefix)

    # Every field the dataclass declares got an env override -- fail
    # loudly (rather than silently) if a future field is added here
    # without a matching env_values entry above.
    field_names = {f.name for f in fields(profile)}
    assert field_names == {name.lower() for name in env_values}

    assert profile.name == 'env_region'
    assert profile.detector_model == 'env_detector'
    assert profile.detector_version == '2'
    assert profile.input_size == 512
    assert profile.confidence_floor == 0.55
    assert profile.batch_limit == 32
    assert profile.letterbox_fill == (10, 20, 30)
    assert profile.text_hint_aspect_min == 1.1
    assert profile.text_hint_aspect_max == 5.5
    assert profile.text_hint_rec_floor == 0.65
    assert profile.text_hint_len_min == 3
    assert profile.text_hint_len_max == 12
    assert profile.text_hint_enabled is False
    assert profile.text_hint_require_letters_and_digits is True
    assert profile.parent_classes == frozenset({'car', 'Bus'})
    assert profile.text_recognizer == 'line_reader'
    assert (profile.text_line_reader_model, profile.text_line_reader_version) == (
        'env_line_reader',
        '7',
    )
    assert (profile.gate_hit_rate, profile.gate_hit_window) == (True, 30)
    assert (profile.gate_hit_miss_threshold, profile.gate_hit_sample_floor) == (25, 0.2)
    assert profile.auto_confirm_aspect == (0.25, 4.5)
    assert profile.auto_confirm_area_frac == (0.01, 0.75)
    assert profile.text_pattern == r'[0-9]{3,}'
    assert profile.segmenter_name == 'env_segmenter'
    assert profile.segmenter_version == '3'
    assert profile.human_detector_name == 'env_human'
    assert profile.human_detector_version == '4'
    assert profile.ocr_rec_model == 'env_ocr_rec'
    assert profile.ocr_rec_version == '6'
    assert profile.text_reader == 'both'
    assert profile.text_crop_margin == 0.02
    assert profile.text_crop_min_height == 72
    assert profile.text_min_height_ratio == 0.55
    assert profile.text_border_margin == 0.1
    assert profile.text_uppercase is True
    assert profile.text_charset == '[A-Z0-9]'
    assert profile.text_join == '-'
    assert profile.text_len_min == 3
    assert profile.text_len_max == 9
    assert profile.text_stopwords == frozenset({'alpha', 'beta'})
    assert profile.text_min_confidence == 0.4
    assert profile.text_format == '[A-Z]{3}[0-9]{3}'
    assert profile.text_placeholders == frozenset({'XX11', 'YY22'})
    assert profile.text_reject_sequences is True
    assert profile.text_confusables == {'O': '0', 'I': '1'}
    assert profile.plate_text is True
    assert profile.text_confident_char_min == 0.95
    assert profile.text_vote_method == 'aligned_vote'
    assert profile.text_vote_basis == 'near_dup'
    assert profile.text_vote_window_s == 8.5
    assert profile.text_vote_min_frames == 3
    assert profile.item_text_enabled is False
    assert profile.item_text_min_confidence == 0.7
    assert profile.segmenter_text_prompt == 'env prompt'
    assert profile.secondary_shape_groups == frozenset({'group_a', 'group_b'})
    assert profile.assigns_class is True
    assert profile.labels_path == '/models/proposer/labels.txt'
    assert profile.region_class_name == 'env_region_class'
    assert profile.display_name == 'Env Regions'
    assert profile.display_name_singular == 'Env Region'


def test_region_class_name_and_display_name_default_empty() -> None:
    profile = DetectionProfile(name='region')
    assert profile.region_class_name == ''
    assert profile.display_name == ''
    assert profile.display_name_singular == ''


def test_from_env_overrides_only_set_vars_others_default(monkeypatch) -> None:
    monkeypatch.setenv('OP_TEST_DETECTION_TEXT_HINT_ASPECT_MIN', '0.1')
    profile = DetectionProfile.from_env('OP_TEST_DETECTION_')
    assert profile.text_hint_aspect_min == 0.1
    # Unset vars fall back to the dataclass default.
    assert profile.name == 'region'
    assert profile.ocr_rec_model == 'paddleocr_rec_trt_uint8'
    assert profile.segmenter_name == 'sam3'


def test_from_env_name_kwarg_used_when_name_env_unset() -> None:
    profile = DetectionProfile.from_env('OP_TEST_DETECTION_', name='custom_default_name')
    assert profile.name == 'custom_default_name'


def test_two_distinct_profiles_are_independent() -> None:
    """A second, distinct profile through the same cascade must not
    share mutable state with the first."""
    region_a = DetectionProfile(name='license_plate', detector_model='region_det_test')
    box = DetectionProfile(
        name='box',
        detector_model='box_detector_v1',
        text_hint_aspect_min=0.5,
        text_hint_aspect_max=2.0,
        secondary_shape_groups=frozenset({'small_box', 'large_box'}),
    )
    assert region_a.detector_model != box.detector_model
    assert region_a.text_hint_aspect_min != box.text_hint_aspect_min
    assert box.secondary_shape_groups == frozenset({'small_box', 'large_box'})
    assert region_a.secondary_shape_groups == frozenset()


def test_the_shipped_example_marks_its_regions_as_plate_text_with_no_confident_tier() -> None:
    assert EXAMPLE_LICENSE_PLATE_PROFILE.plate_text is True
    assert EXAMPLE_LICENSE_PLATE_PROFILE.text_confident_char_min == 0.0


def test_item_text_defaults_are_what_the_environment_defaulted_to() -> None:
    profile = DetectionProfile(name='region')
    assert profile.item_text_enabled is True
    assert profile.item_text_min_confidence == 0.5


def test_from_values_reads_a_mapping_as_from_env_reads_the_environment() -> None:
    values = {
        'IMP_NAME': 'imported',
        'IMP_TEXT_MIN_CONFIDENCE': ' 0.4 ',
        'IMP_ITEM_TEXT_ENABLED': 'no',
        'IMP_TEXT_STOPWORDS': 'a, b',
        'IMP_INPUT_SIZE': '',
        'OTHER_NAME': 'ignored',
    }
    profile = DetectionProfile.from_values(values, 'IMP_')
    assert profile.name == 'imported'
    assert profile.text_min_confidence == 0.4
    assert profile.item_text_enabled is False
    assert profile.text_stopwords == frozenset({'a', 'b'})
    assert profile.input_size == DetectionProfile(name='x').input_size


def test_from_values_names_the_entry_it_cannot_read() -> None:
    with pytest.raises(EnvError) as caught:
        DetectionProfile.from_values({'IMP_TEXT_MIN_CONFIDENCE': 'high'}, 'IMP_')
    assert caught.value.name == 'IMP_TEXT_MIN_CONFIDENCE'
