"""The region profile's four vote fields: the method (off by default), the basis, the window and the
smallest group."""

from __future__ import annotations

import dataclasses

import pytest
from _region_profile_fixture import NEUTRAL_REGION_PROFILE

from src.config.detection_profile import TEXT_VOTE_BASES, TEXT_VOTE_METHODS, DetectionProfile
from src.routers.curation import _region_profile_schema as schema
from src.routers.curation._region_profile_models import RegionProfileBody
from src.services.config_store.profile_field_checks import (
    PROFILE_FIELD_RANGES,
    _check_ranges,
    _check_text_mode,
)
from src.services.detection.profile_registry import region_profile_from_dict


FIELDS = ('text_vote_method', 'text_vote_basis', 'text_vote_window_s', 'text_vote_min_frames')
DEFAULTS = ('off', 'capture_window', 5.0, 2)


def test_a_profile_does_not_vote_until_it_says_so() -> None:
    profile = DetectionProfile(name='region')
    assert tuple(getattr(profile, f) for f in FIELDS) == DEFAULTS
    assert 'off' in TEXT_VOTE_METHODS
    assert 'capture_window' in TEXT_VOTE_BASES


def test_the_body_and_the_dataclass_carry_the_same_fields() -> None:
    body = RegionProfileBody()
    assert tuple(getattr(body, f) for f in FIELDS) == DEFAULTS
    profile = region_profile_from_dict(
        {
            'name': 'p',
            'text_vote_method': 'aligned_vote',
            'text_vote_basis': 'near_dup',
            'text_vote_window_s': 8.0,
            'text_vote_min_frames': 3,
        }
    )
    assert tuple(getattr(profile, f) for f in FIELDS) == ('aligned_vote', 'near_dup', 8.0, 3)


def test_the_form_schema_shows_the_four_in_the_text_group_with_help() -> None:
    rows = {r.field: r for r in schema.build_region_profile_schema().fields}
    for name in FIELDS:
        assert rows[name].group == 'text'
        assert rows[name].help
    assert (rows['text_vote_min_frames'].min, rows['text_vote_min_frames'].max) == (2, 64)


@pytest.mark.parametrize(
    ('field', 'value'),
    [('text_vote_window_s', -1.0), ('text_vote_window_s', 3601.0), ('text_vote_min_frames', 1)],
)
def test_a_number_outside_its_range_is_refused(field: str, value: float) -> None:
    profile = dataclasses.replace(NEUTRAL_REGION_PROFILE, **{field: value})
    assert [i.field for i in _check_ranges(profile)] == [field]
    assert field in PROFILE_FIELD_RANGES


@pytest.mark.parametrize(
    ('field', 'value'), [('text_vote_method', 'majority'), ('text_vote_basis', 'burst')]
)
def test_an_unknown_method_or_basis_is_refused(field: str, value: str) -> None:
    profile = dataclasses.replace(NEUTRAL_REGION_PROFILE, **{field: value})
    (issue,) = [i for i in _check_text_mode(profile) if i.field == field]
    assert issue.severity == 'error'


def test_the_known_values_pass() -> None:
    for method in TEXT_VOTE_METHODS:
        for basis in TEXT_VOTE_BASES:
            profile = dataclasses.replace(
                NEUTRAL_REGION_PROFILE, text_vote_method=method, text_vote_basis=basis
            )
            assert not [i for i in _check_text_mode(profile) if i.field in FIELDS]


def test_a_text_free_profile_is_told_the_vote_has_no_effect() -> None:
    profile = dataclasses.replace(
        NEUTRAL_REGION_PROFILE, text_reader='none', text_vote_method='aligned_vote'
    )
    (issue,) = [i for i in _check_text_mode(profile) if i.code == 'text_fields_ignored']
    assert 'text_vote_method' in issue.detail['fields']
