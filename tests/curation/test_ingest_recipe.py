"""The ingest recipe: the core library's flags and encoder reach the engine plan."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.config import DetectionProfile
from src.config.settings import TritonModelConfig
from src.services.curation.ingest_gpu_decode import ingest_engine_plan
from src.services.curation.ingest_policy import IngestPolicy
from src.services.curation.ingest_recipe import CoreFlags, core_recipe, curation_recipe


if TYPE_CHECKING:
    import pytest


def _service(recipe: Any) -> Any:
    return SimpleNamespace(
        profile=DetectionProfile(
            name='primary',
            detector_model='det-a',
            detector_version='1',
            assigns_class=True,
            input_size=640,
            confidence_floor=0.25,
        ),
        later_profiles=(),
        suppression={},
        policy=IngestPolicy(),
        recipe=recipe,
    )


def _branches(flags: CoreFlags) -> tuple[str, ...]:
    return ingest_engine_plan(_service(core_recipe(flags)), library=True).branches


def test_all_flags_on_runs_every_core_branch() -> None:
    assert _branches(CoreFlags()) == (
        'detect',
        'embed_frame',
        'embed_crops',
        'faces',
        'face_embed',
        'ocr',
    )


def test_faces_off_leaves_the_face_branches_out() -> None:
    branches = _branches(CoreFlags(faces=False))
    assert 'faces' not in branches
    assert 'face_embed' not in branches
    assert 'ocr' in branches


def test_ocr_off_leaves_the_text_branch_out() -> None:
    assert 'ocr' not in _branches(CoreFlags(ocr=False))


def test_clip_off_computes_no_frame_vector() -> None:
    plan = ingest_engine_plan(_service(core_recipe(CoreFlags(clip=False))), library=True)
    assert 'embed_frame' not in plan.branches
    assert plan.embed is None


def test_detection_off_runs_no_detector_and_no_crop_encoder() -> None:
    plan = ingest_engine_plan(_service(core_recipe(CoreFlags(detection=False))), library=True)
    assert 'detect' not in plan.branches
    assert 'embed_crops' not in plan.branches
    assert plan.detector is None
    assert plan.crop_embed is None
    assert plan.crops == 'none'


def test_every_flag_off_stores_the_photo_with_no_analysis() -> None:
    flags = CoreFlags(detection=False, clip=False, faces=False, ocr=False)
    plan = ingest_engine_plan(_service(core_recipe(flags)), library=True)
    assert plan.branches == ()
    assert plan.detector is None
    assert plan.embed is None
    assert plan.faces is None
    assert plan.ocr is None


def test_a_face_flag_is_dropped_when_the_deployment_has_faces_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    assert 'faces' not in _branches(CoreFlags(faces=True))


def test_a_mobileclip_core_plans_the_mobileclip_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    plan = ingest_engine_plan(_service(core_recipe(CoreFlags())), library=True)
    assert plan.embed is not None
    assert plan.embed.model == TritonModelConfig.CLIP_IMAGE_MODEL
    assert plan.crop_embed is not None
    assert plan.crop_embed.model == TritonModelConfig.CLIP_IMAGE_MODEL


def test_a_pe_core_and_a_workspace_project_plan_their_own_encoders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')
    core = ingest_engine_plan(_service(core_recipe(CoreFlags())), library=True)
    workspace = ingest_engine_plan(_service(curation_recipe()), library=False)
    assert core.embed is not None
    assert core.embed.model == TritonModelConfig.PE_IMAGE_MODEL
    assert workspace.embed is not None
    assert workspace.embed.model == TritonModelConfig.PE_IMAGE_MODEL
    assert 'faces' not in workspace.branches
