"""The region profile's two text-on-an-object fields: whether its regions are identity text, and the
per-character cut of the confident tier."""

from __future__ import annotations

import dataclasses

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.config.detection_profile import DetectionProfile
from src.routers.curation import _region_profile_schema as schema
from src.routers.curation._region_profile_models import RegionProfileBody
from src.services.config_store.profile_field_checks import PROFILE_FIELD_RANGES, _check_text_mode
from src.services.detection.profile_registry import region_profile_from_dict


def test_a_profile_is_not_identity_text_and_has_no_confident_tier_until_it_says_so() -> None:
    profile = DetectionProfile(name='region')
    assert (profile.identity_text, profile.text_confident_char_min) == (False, 0.0)


def test_the_body_and_the_dataclass_carry_the_same_two_fields() -> None:
    body = RegionProfileBody()
    assert (body.identity_text, body.text_confident_char_min) == (False, 0.0)
    profile = region_profile_from_dict(
        {'name': 'p', 'identity_text': True, 'text_confident_char_min': 0.95}
    )
    assert (profile.identity_text, profile.text_confident_char_min) == (True, 0.95)


def test_the_form_schema_shows_both_in_the_text_group() -> None:
    rows = {r.field: r for r in schema.build_region_profile_schema().fields}
    assert rows['identity_text'].group == 'text'
    assert rows['identity_text'].type == 'bool'
    assert rows['text_confident_char_min'].group == 'text'
    assert (rows['text_confident_char_min'].min, rows['text_confident_char_min'].max) == (0.0, 1.0)
    assert rows['identity_text'].help
    assert rows['text_confident_char_min'].help


@pytest.mark.parametrize('value', [-0.01, 1.01])
def test_the_cut_is_a_probability(value: float) -> None:
    from src.services.config_store.profile_field_checks import _check_ranges

    profile = dataclasses.replace(NEUTRAL_REGION_PROFILE, text_confident_char_min=value)
    issues = _check_ranges(profile)
    assert [i.field for i in issues] == ['text_confident_char_min']
    assert PROFILE_FIELD_RANGES['text_confident_char_min'] == (0.0, 1.0)


def test_a_text_free_profile_is_told_the_cut_has_no_effect() -> None:
    profile = dataclasses.replace(
        NEUTRAL_REGION_PROFILE, text_reader='none', text_confident_char_min=0.9
    )
    (issue,) = [i for i in _check_text_mode(profile) if i.code == 'text_fields_ignored']
    assert 'text_confident_char_min' in issue.detail['fields']
