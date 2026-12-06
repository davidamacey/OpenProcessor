"""The capability document's rules: every feature, every reason, no database (the facts are built here)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.config import get_settings
from src.schemas.curation.system_capabilities import CapabilityFeature, CapabilityGpu
from src.services.core_encoder import core_encoder
from src.services.system_capabilities import (
    LOCAL_VLM_MIN_MEMORY_MIB,
    Facts,
    built_models,
    export_off_words,
    features,
)


def _all_models() -> frozenset[str]:
    models = get_settings().models
    core = core_encoder()
    return frozenset(
        {
            models.FACE_DETECT_MODEL,
            models.ARCFACE_MODEL,
            models.OCR_DET_MODEL,
            models.OCR_REC_MODEL,
            core.frame.model,
            core.text_model,
        }
    )


def _gpu(memory_mib: int) -> CapabilityGpu:
    return CapabilityGpu(
        name='card', memory_mib=memory_mib, compute_capability='8.6', budget_mib=7168
    )


def _facts(**over: object) -> Facts:
    base = Facts(
        footprint='standard',
        tiers=None,
        gpu=_gpu(49152),
        built_models=_all_models(),
        endpoint_configured=True,
        faces_enabled=True,
        semantic_search_enabled=True,
        video_analyse=True,
    )
    return replace(base, **over)  # type: ignore[arg-type]


def _row(facts: Facts, name: str) -> CapabilityFeature:
    return next(f for f in features(facts) if f.name == name)


def test_a_full_deployment_has_every_feature_on_in_the_fixed_order() -> None:
    rows = features(_facts())
    assert [r.name for r in rows] == [
        'video_analysis',
        'local_vlm',
        'photo_lookup',
        'training',
        'slideshow_render',
        'workspaces',
        'faces',
        'copy_text',
        'semantic_search',
        'phone_upload',
        'model_upload',
    ]
    assert all(r.available and r.reason is None and r.words for r in rows)


def test_a_feature_that_is_on_never_carries_a_reason_and_one_that_is_off_always_does() -> None:
    for facts in (
        _facts(),
        _facts(
            footprint='tiny', tiers=('core',), built_models=frozenset(), endpoint_configured=False
        ),
    ):
        for row in features(facts):
            assert (row.reason is None) == row.available


@pytest.mark.parametrize(
    ('feature', 'command_tiers'),
    [
        ('local_vlm', 'core,vlm,cropwright'),
        ('training', 'core,trainer,cropwright'),
        ('slideshow_render', 'core,cropwright,render'),
        ('workspaces', 'core,curation,cropwright'),
    ],
)
def test_a_missing_tier_says_the_installer_command_that_adds_it(
    feature: str, command_tiers: str
) -> None:
    row = _row(_facts(tiers=('core', 'cropwright')), feature)
    assert (row.available, row.reason) == (False, 'tier_off')
    assert f'--tiers {command_tiers}' in row.words


def test_an_unmanaged_install_counts_every_tier_as_installed() -> None:
    assert _row(_facts(tiers=None), 'training').available


def test_the_tiny_footprint_turns_off_the_heavy_features_and_keeps_the_basics() -> None:
    facts = _facts(
        footprint='tiny', tiers=('core', 'curation', 'trainer', 'render', 'vlm'), gpu=_gpu(4096)
    )
    off = {r.name: r.reason for r in features(facts) if not r.available}
    assert off == {
        'video_analysis': 'footprint_off',
        'local_vlm': 'gpu_too_small',
        'training': 'footprint_off',
        'slideshow_render': 'footprint_off',
        'model_upload': 'footprint_off',
    }


def test_the_local_labeling_model_needs_a_big_enough_card() -> None:
    small = _row(_facts(gpu=_gpu(LOCAL_VLM_MIN_MEMORY_MIB - 1)), 'local_vlm')
    assert (small.available, small.reason) == (False, 'gpu_too_small')
    assert _row(_facts(gpu=_gpu(LOCAL_VLM_MIN_MEMORY_MIB)), 'local_vlm').available
    assert _row(_facts(gpu=None), 'local_vlm').available


def test_the_photo_lookup_needs_a_labeling_endpoint() -> None:
    row = _row(_facts(endpoint_configured=False), 'photo_lookup')
    assert (row.available, row.reason) == (False, 'endpoint_not_configured')


def test_video_analysis_off_by_the_setting() -> None:
    row = _row(_facts(video_analyse=False), 'video_analysis')
    assert (row.available, row.reason) == (False, 'footprint_off')
    assert 'OP_VIDEO_ANALYSE' in row.words


@pytest.mark.parametrize('feature', ['faces', 'copy_text', 'semantic_search'])
def test_a_feature_without_its_models_says_which_are_missing(feature: str) -> None:
    row = _row(_facts(built_models=frozenset()), feature)
    assert (row.available, row.reason) == (False, 'model_not_built')
    assert 'models install' in row.words


def test_faces_and_search_switched_off_by_their_settings() -> None:
    assert _row(_facts(faces_enabled=False), 'faces').reason == 'footprint_off'
    assert _row(_facts(semantic_search_enabled=False), 'semantic_search').reason == 'footprint_off'


def test_model_upload_is_off_on_home_footprints_and_names_the_command() -> None:
    for name in ('tiny', 'small'):
        row = _row(_facts(footprint=name), 'model_upload')
        assert (row.available, row.reason) == (False, 'footprint_off')
        assert row.words == export_off_words(name)
        assert '--profile export' in row.words
    assert _row(_facts(footprint='standard'), 'model_upload').available


def test_a_model_an_idle_unload_left_counts_as_built_only_on_demand() -> None:
    states = {('a', 'ready'), ('b', 'unavailable'), ('c', 'loading'), ('d', 'unloading')}
    assert built_models(states, on_demand=False) == {'a', 'c', 'd'}
    assert built_models(states, on_demand=True) == {'a', 'b', 'c', 'd'}


def test_every_feature_has_a_label_to_show() -> None:
    assert all(r.label and r.label != r.name for r in features(_facts()))
