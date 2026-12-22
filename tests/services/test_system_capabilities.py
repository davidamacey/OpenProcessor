"""The capability document's rules: every feature, every reason, no database (the facts are built here)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.config import get_settings
from src.config.faces import FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER
from src.config.plate_text import PLATE_DETECTOR_MODEL, PLATE_READER_MODEL
from src.schemas.curation.system_capabilities import CapabilityFeature, CapabilityGpu
from src.services.core_encoder import install_encoder
from src.services.system_capabilities import (
    LOCAL_VLM_MIN_MEMORY_MIB,
    Facts,
    built_models,
    features,
    plate_text_status_of,
)


def _all_models() -> frozenset[str]:
    models = get_settings().models
    core = install_encoder()
    return frozenset(
        {
            FRAME_ENGINE_FACE_DETECTOR,
            FRAME_ENGINE_FACE_RECOGNISER,
            models.OCR_DET_MODEL,
            models.OCR_REC_MODEL,
            PLATE_DETECTOR_MODEL,
            PLATE_READER_MODEL,
            core.frame.model,
            core.text_model,
        }
    )


def _gpu(memory_mib: int) -> CapabilityGpu:
    return CapabilityGpu(
        name='card', memory_mib=memory_mib, compute_capability='8.6', budget_mib=7168
    )


def _facts(**over: Any) -> Facts:
    base = Facts(
        footprint='standard',
        tiers=None,
        gpu=_gpu(49152),
        built_models=_all_models(),
        endpoint_configured=True,
        faces_enabled=True,
        video_analyse=True,
    )
    return replace(base, **over)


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
        'plate_text',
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


def test_faces_switched_off_by_their_setting() -> None:
    assert _row(_facts(faces_enabled=False), 'faces').reason == 'footprint_off'


@pytest.mark.parametrize('name', ['tiny', 'small', 'standard'])
def test_model_upload_is_on_for_every_footprint(name: str) -> None:
    row = _row(_facts(footprint=name), 'model_upload')
    assert (row.available, row.reason) == (True, None)


def test_a_model_an_idle_unload_left_counts_as_built() -> None:
    states = {('a', 'ready'), ('b', 'unavailable'), ('c', 'loading'), ('d', 'unloading')}
    assert built_models(states) == {'a', 'b', 'c', 'd'}


def test_every_feature_has_a_label_to_show() -> None:
    assert all(r.label and r.label != r.name for r in features(_facts()))


def test_plates_are_read_by_the_pair_when_every_model_is_built() -> None:
    row = _row(_facts(), 'plate_text')
    assert row.available
    assert plate_text_status_of(_all_models()).reader == 'pair'


def test_plate_reading_is_off_without_the_detector_and_the_words_name_the_install_group() -> None:
    row = _row(_facts(built_models=_all_models() - {PLATE_DETECTOR_MODEL}), 'plate_text')
    assert (row.available, row.reason) == (False, 'model_not_built')
    assert f'--only {PLATE_DETECTOR_MODEL}' in row.words


def test_the_missing_detector_words_say_it_is_not_published_and_where_to_put_yours() -> None:
    """The plate detector is the project's own and unpublished: an install has it only when the user
    supplied one, so the words name the file to supply and not a download."""
    status = plate_text_status_of(_all_models() - {PLATE_DETECTOR_MODEL})
    assert not status.available
    assert 'not published' in status.words
    assert f'pytorch_models/{PLATE_DETECTOR_MODEL}/{PLATE_DETECTOR_MODEL}.pt' in status.words


def test_plate_reading_is_off_without_pp_ocr() -> None:
    models = get_settings().models
    row = _row(_facts(built_models=_all_models() - {models.OCR_REC_MODEL}), 'plate_text')
    assert (row.available, row.reason) == (False, 'model_not_built')
    assert models.OCR_REC_MODEL in row.words


def test_without_the_plate_reader_pp_ocr_reads_alone_and_the_words_say_so() -> None:
    built = _all_models() - {PLATE_READER_MODEL}
    status = plate_text_status_of(built)
    assert (status.available, status.reader) == (True, 'ocr_only')
    assert 'PP-OCR alone' in status.words
    assert _row(_facts(built_models=built), 'plate_text').available


@pytest.mark.parametrize(
    ('model', 'name'),
    [
        (FRAME_ENGINE_FACE_DETECTOR, 'faces'),
        ('paddleocr_det_trt_uint8', 'copy_text'),
        ('paddleocr_det_trt_uint8', 'plate_text'),
        (PLATE_DETECTOR_MODEL, 'plate_text'),
        ('pe_text_encoder', 'semantic_search'),
    ],
)
def test_a_model_turned_off_takes_its_feature_away_and_the_words_name_it(
    model: str, name: str
) -> None:
    row = _row(_facts(turned_off=frozenset({model})), name)
    assert (row.available, row.reason) == (False, 'model_turned_off')
    assert model in row.words
    assert 'turned off' in row.words


def test_a_model_that_is_not_built_is_said_before_it_is_turned_off() -> None:
    facts = _facts(
        built_models=_all_models() - {PLATE_DETECTOR_MODEL},
        turned_off=frozenset({PLATE_DETECTOR_MODEL}),
    )
    assert _row(facts, 'plate_text').reason == 'model_not_built'


def test_the_plate_reader_being_off_leaves_pp_ocr_reading_alone() -> None:
    status = plate_text_status_of(_all_models(), frozenset({PLATE_READER_MODEL}))
    assert (status.available, status.reader) == (True, 'ocr_only')
    assert 'turned off' in status.words


def test_faces_need_the_face_builds_the_frame_engine_runs_not_the_fp32_pair() -> None:
    models = get_settings().models
    assert not {models.FACE_DETECT_MODEL, models.ARCFACE_MODEL} & _all_models()
    assert _row(_facts(), 'faces').available
    missing = _row(_facts(built_models=_all_models() - {FRAME_ENGINE_FACE_DETECTOR}), 'faces')
    assert (missing.available, missing.reason) == (False, 'model_not_built')
    assert FRAME_ENGINE_FACE_DETECTOR in (missing.words or '')
