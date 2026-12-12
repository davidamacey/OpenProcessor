"""The PE-Core variant models are opt-in: no tier installs them, nothing preloads them, nothing requires them.

They are built on request (``install_weights.py <model>`` in the export container, ``export/model_sources.py``) and
loaded by name; the default install of the library and of the project tiers is what it was before they existed
(plan 14 TK6a).
"""

from __future__ import annotations

import importlib
import sys

import pytest
from installer_harness import REPO_ROOT


sys.path.insert(0, str(REPO_ROOT / 'export'))
ms = importlib.import_module('model_sources')

LIB = 'scripts/lib/model_setup.sh'
VARIANT_MODELS = (
    'pe_crop_encoder_168',
    'pe_crop_encoder_112',
    'pe_b16_crop_encoder',
    'pe_b16_text_encoder',
    'pe_s16_crop_encoder',
    'pe_t16_crop_encoder',
)


def _source(extra: str) -> str:
    return f'set -euo pipefail; source {LIB}; {extra}'


@pytest.mark.parametrize('tiers', ['core', 'core curation', 'curation', 'core curation video'])
def test_no_tier_installs_or_requires_a_variant(bash, tiers: str) -> None:
    installed = bash(_source(f'model_setup_all_models "{tiers}"')).stdout.split()
    required = bash(_source(f'model_setup_required_models "{tiers}"')).stdout.strip().split(',')
    for model in VARIANT_MODELS:
        assert model not in installed, model
        assert model not in required, model


def test_no_variant_is_in_the_default_preload() -> None:
    from compose._helpers import default_model_preload

    assert not set(VARIANT_MODELS) & set(default_model_preload())


def test_every_variant_has_a_recipe_so_an_explicit_install_can_build_it() -> None:
    for model in VARIANT_MODELS:
        recipe = ms.recipe_of(model)
        assert recipe is not None, model
        assert model in recipe.models
        assert recipe.supplied == ()
