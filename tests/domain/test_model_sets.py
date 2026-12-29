"""The one table of model sets (``src/domain/model_sets.py``): which models load together, what each is for and
which stages need it. Every model the installer's groups install is in exactly one set, and what a plan with every
stage on calls is what the table says those stages need."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from src.config.settings import ServedModels
from src.domain import frame_engine_wire as wire, model_sets
from src.services import engine_faces, engine_inference


if TYPE_CHECKING:
    from src.domain.processing_choice import ProcessingStage


REPO = Path(__file__).resolve().parents[2]
ENCODERS: tuple[model_sets.EncoderFamily, ...] = ('pe', 'mobileclip')


def _installed_models() -> set[str]:
    """Every repository model of every install group, read from the shell table itself."""
    script = (
        'source scripts/lib/model_groups.sh; '
        'for g in "${MODEL_SETUP_ALL_GROUPS[@]}"; do model_setup_group_models "$g"; done'
    )
    done = subprocess.run(
        ['bash', '-c', script], cwd=REPO, capture_output=True, text=True, check=True, timeout=60
    )
    return set(done.stdout.split())


@pytest.mark.parametrize('encoder', ENCODERS)
def test_every_installed_model_is_in_exactly_one_set(encoder: model_sets.EncoderFamily) -> None:
    names = [entry.name for entry in model_sets.catalogue(encoder)]
    assert len(names) == len(set(names)), 'a model is named twice'
    assert set(names) == _installed_models()
    for entry in model_sets.catalogue(encoder):
        assert entry.purpose.endswith('.'), entry.name


def test_the_library_ingest_set_is_nine_models() -> None:
    got = [e.name for e in model_sets.catalogue('pe') if e.model_set == 'library_ingest']
    assert got == [
        'yolo26_small_trt',
        'scrfd_10g_bnkps_uint8',
        'arcface_w600k_r50_uint8',
        'facemesh_v2',
        'blendshape_v2',
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
        'pe_image_encoder',
        'pe_text_encoder',
    ]


def test_the_other_sets_follow_the_active_family() -> None:
    by_name = {e.name: e.model_set for e in model_sets.catalogue('pe')}
    assert by_name['pe_crop_encoder'] == 'box_vectors'
    assert by_name['mobileclip2_s2_image_encoder'] == 'other_family'
    assert by_name['yolov11_small_trt_end2end'] == 'detectors'
    assert by_name['yolo26_small_pose'] == 'poses'
    assert by_name['plate_detector'] == by_name['plate_reader'] == 'plates'
    other = {e.name: e.model_set for e in model_sets.catalogue('mobileclip')}
    assert other['mobileclip2_s2_image_encoder'] == 'library_ingest'
    assert other['pe_crop_encoder'] == other['pe_image_encoder'] == 'other_family'


def test_the_plate_models_are_an_add_on_and_every_other_listed_model_is_built_in() -> None:
    kinds = {e.name: e.kind for e in model_sets.catalogue('pe')}
    assert {n for n, k in kinds.items() if k == 'add_on'} == {'plate_detector', 'plate_reader'}
    assert set(kinds.values()) == {'add_on', 'built_in'}


def test_a_name_the_table_does_not_list_is_an_uploaded_detector() -> None:
    entry = model_sets.entry_of('my_forklift_detector', encoder='pe')
    assert (entry.model_set, entry.kind, entry.stages) == ('detectors', 'uploaded', ('detect',))
    assert model_sets.entry_of('pe_image_encoder', encoder='pe').model_set == 'library_ingest'


def test_models_of_names_the_models_of_the_stages_only() -> None:
    assert model_sets.models_of({'embed_crops'}, encoder='pe') == ('pe_crop_encoder',)
    assert model_sets.models_of({'embed_crops'}, encoder='mobileclip') == (
        'mobileclip2_s2_image_encoder',
    )
    assert model_sets.models_of({'pose'}, encoder='pe') == ('yolo26_small_pose',)
    assert model_sets.models_of({'plates'}, encoder='pe') == (
        'paddleocr_det_trt_uint8',
        'paddleocr_rec_trt_uint8',
        'plate_detector',
        'plate_reader',
    )
    # the old default and an uploaded detector are named by a profile, never by a stage
    assert model_sets.models_of({'detect'}, encoder='pe') == ('yolo26_small_trt',)
    assert model_sets.models_of((), encoder='pe') == ()


def test_stages_without_names_what_cannot_run_and_what_depends_on_it() -> None:
    off = model_sets.stages_without
    assert off({'pe_crop_encoder'}, encoder='pe') == {'embed_crops', 'clustering'}
    assert off({'pe_image_encoder'}, encoder='pe') == {'embed_frame', 'near_duplicates'}
    assert off({'pe_text_encoder'}, encoder='pe') == set()
    # the reader is optional: PP-OCR reads the plates without it
    assert off({'plate_reader'}, encoder='pe') == set()
    assert off({'plate_detector'}, encoder='pe') == {'plates'}
    assert off({'paddleocr_rec_trt_uint8'}, encoder='pe') == {'ocr', 'plates'}
    # without the detector a crop can still come from a pose model's person box
    assert off({'yolo26_small_trt'}, encoder='pe') == {'detect', 'region', 'plates', 'face_traits'}
    both = off({'yolo26_small_trt', 'yolo26_small_pose'}, encoder='pe')
    # a rotated box can still supply the crops: the table names no model for ``obb`` until its engine is built by the
    # export batch, so nothing can switch that stage off yet
    assert {'detect', 'pose'} <= both
    assert not {'obb', 'embed_crops', 'clustering'} & both
    # a model of the family that is not active blocks nothing
    assert off({'mobileclip2_s2_image_encoder'}, encoder='pe') == set()


def test_a_plan_with_a_second_detector_names_it() -> None:
    plan = wire.EnginePlan(
        branches=('detect',),
        detector=wire.DetectorSpec(model_sets.DEFAULT_DETECTOR_MODEL, 640, 114),
        more_detectors=(wire.ExtraDetectorSpec('my_parts_detector', 640, 114),),
    )
    assert engine_inference.plan_models(plan) == (
        model_sets.DEFAULT_DETECTOR_MODEL,
        'my_parts_detector',
    )


def test_a_plan_with_every_stage_on_calls_what_the_table_names() -> None:
    """``plan_models`` is what the on-demand load loads: a model it leaves out is never loaded before the call."""
    plan = wire.EnginePlan(
        branches=(
            'detect',
            'pose',
            'embed_frame',
            'embed_crops',
            'faces',
            'face_embed',
            'expressions',
            'ocr',
        ),
        detector=wire.DetectorSpec(model_sets.DEFAULT_DETECTOR_MODEL, 640, 114),
        pose=wire.PoseSpec(ServedModels.POSE_MODEL, 640, 114),
        embed=wire.EmbedSpec(ServedModels.PE_IMAGE_MODEL, 336),
        crop_embed=wire.CropEmbedSpec(ServedModels.PE_CROP_MODEL, 224, 16),
        faces=engine_faces.face_spec(0.5),
        expressions=engine_faces.expression_spec(),
        ocr=engine_inference.ocr_spec(),
    )
    stages: set[ProcessingStage] = {
        'detect',
        'pose',
        'embed_frame',
        'embed_crops',
        'faces',
        'expressions',
        'ocr',
    }
    assert set(engine_inference.plan_models(plan)) == set(
        model_sets.models_of(stages, encoder='pe')
    )
