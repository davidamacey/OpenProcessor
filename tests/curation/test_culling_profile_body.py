"""The body of the config kind ``culling_profile``: every key documented, the tiers in one copy."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.domain.stack_pick import TIERS, active_tiers
from src.schemas.curation.culling_profile import CullingProfileBody, CullingWeights
from src.schemas.curation.research_config import RESEARCH_BODY_MODELS


def test_the_kind_is_registered_with_its_body_model() -> None:
    assert RESEARCH_BODY_MODELS['culling_profile'] is CullingProfileBody


def test_the_weights_name_exactly_the_tiers_of_the_pick() -> None:
    assert tuple(CullingWeights.model_fields) == TIERS


def test_the_empty_body_is_the_default_profile_with_every_tier_on_but_smiles() -> None:
    body = CullingProfileBody.model_validate({})
    assert body.thresholds.blur_max == 60.0
    assert body.thresholds.exposure_max == 0.25
    assert body.thresholds.duplicate_of_top is True
    assert body.weights.eyes_open == 1.0
    assert body.weights.smiles == 0.0
    assert active_tiers(body.weights.model_dump()) == tuple(t for t in TIERS if t != 'smiles')


def test_a_profile_can_turn_eyes_open_off_and_smiles_on() -> None:
    body = CullingProfileBody.model_validate({'weights': {'eyes_open': 0, 'smiles': 2}})
    tiers = active_tiers(body.weights.model_dump())
    assert 'eyes_open' not in tiers
    assert 'smiles' in tiers


def test_a_weight_of_zero_turns_the_tier_off() -> None:
    body = CullingProfileBody.model_validate({'weights': {'face_sharpness': 0}})
    assert 'face_sharpness' not in active_tiers(body.weights.model_dump())


@pytest.mark.parametrize(
    'body',
    [
        {'weights': {'smile': 1}},
        {'weights': {'sharpness': -1}},
        {'thresholds': {'blur_max': -0.1}},
        {'thresholds': {'exposure_max': 1.5}},
        {'thresholds': {'eyes_closed_max': 0.5}},
        {'extra': 1},
    ],
)
def test_a_misspelt_or_out_of_range_key_is_refused(body: dict) -> None:
    with pytest.raises(ValidationError):
        CullingProfileBody.model_validate(body)


def test_every_key_is_documented_in_the_served_schema() -> None:
    schema = CullingProfileBody.model_json_schema()
    for name in ('CullingThresholds', 'CullingWeights'):
        for key, prop in schema['$defs'][name]['properties'].items():
            assert prop.get('description'), f'{name}.{key} has no description'
