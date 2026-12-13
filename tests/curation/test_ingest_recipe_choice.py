"""The ingest recipe follows the project's processing choice: the choice decides the engine plan.

These assert on the engine plan's branch list (what the engine would be asked to run), never on the choice
object: a choice that is read and then ignored would pass a test of the object.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _switch_sets import faces_switch

from src.config import DetectionProfile
from src.config.settings import TritonModelConfig
from src.domain.processing_choice import PRESET_STAGES, ProcessingStage, narrow, resolve_choice
from src.services.core_encoder import install_encoder
from src.services.curation.ingest_gpu_decode import ingest_derived_spec, ingest_engine_plan
from src.services.curation.ingest_policy import IngestPolicy
from src.services.curation.ingest_recipe import IngestRecipe, curation_recipe
from src.services.library.settings import LibraryValues


if TYPE_CHECKING:
    from src.domain.processing_choice import ChoiceKind


def _service(recipe: IngestRecipe, *, fill: int = 114) -> Any:
    return SimpleNamespace(
        profile=DetectionProfile(
            name='primary',
            detector_model='det-a',
            detector_version='1',
            assigns_class=True,
            input_size=640,
            confidence_floor=0.25,
            letterbox_fill=(fill, fill, fill),
        ),
        later_profiles=(),
        suppression={},
        policy=IngestPolicy(),
        recipe=recipe,
    )


def _library(*off: ProcessingStage, preset: Any = 'full') -> IngestRecipe:
    choice = resolve_choice('library', preset=preset, allowed=faces_switch(True))
    if off:
        choice = narrow(choice, dict.fromkeys(off, False)).choice
    return curation_recipe(install_encoder(), choice, LibraryValues())


def _branches(recipe: IngestRecipe, *, library: bool = True) -> tuple[str, ...]:
    return ingest_engine_plan(_service(recipe), library=library).branches


EVERYTHING = (
    'detect',
    'embed_frame',
    'embed_crops',
    'faces',
    'face_embed',
    'expressions',
    'ocr',
    'signals',
)


def test_full_runs_every_library_branch() -> None:
    assert _branches(_library()) == EVERYTHING


@pytest.mark.parametrize(
    ('preset', 'expected'),
    [
        ('detect_and_label', ('detect',)),
        ('detect_cluster_label', ('detect', 'embed_crops')),
        ('photo_library', ('embed_frame', 'faces', 'face_embed', 'ocr')),
    ],
)
def test_each_preset_gives_its_exact_engine_plan(preset: Any, expected: tuple[str, ...]) -> None:
    assert _branches(_library(preset=preset)) == expected


def test_a_workspace_plan_is_detection_and_vectors_only() -> None:
    choice = resolve_choice('workspace', preset='full', allowed=faces_switch(True))
    recipe = curation_recipe(None, choice)
    assert _branches(recipe, library=False) == ('detect', 'embed_frame', 'embed_crops')


def test_faces_off_leaves_the_face_branches_out() -> None:
    branches = _branches(_library('faces'))
    assert 'faces' not in branches
    assert 'face_embed' not in branches
    assert 'ocr' in branches


def test_ocr_off_leaves_the_text_branch_out() -> None:
    assert 'ocr' not in _branches(_library('ocr'))


def test_signals_off_leaves_the_signals_branch_out() -> None:
    assert 'signals' not in _branches(_library('signals'))


def test_embed_frame_off_computes_no_frame_vector() -> None:
    """Finding F3: the whole-photo vector was computed for every photo and thrown away when the
    policy said ``none``. With the stage off the engine is not asked for it."""
    plan = ingest_engine_plan(_service(_library('embed_frame')), library=True)
    assert 'embed_frame' not in plan.branches
    assert plan.embed is None
    assert 'embed_crops' in plan.branches  # the crop vectors are another stage


def test_detect_off_needs_no_detector_spec() -> None:
    """Finding F2: a plan without ``detect`` no longer needs a one-grey letterbox fill."""
    recipe = _library('detect')
    mixed_fill = _service(recipe)
    mixed_fill.profile = DetectionProfile(
        name='primary',
        detector_model='det-a',
        detector_version='1',
        assigns_class=True,
        input_size=640,
        confidence_floor=0.25,
        letterbox_fill=(114, 0, 0),
    )
    plan = ingest_engine_plan(mixed_fill, library=True)
    assert 'detect' not in plan.branches
    assert 'embed_crops' not in plan.branches  # a crop needs a box
    assert plan.detector is None
    assert plan.crop_embed is None
    assert plan.crops == 'none'
    assert plan.more_detectors == ()


def test_detect_on_with_mixed_fill_is_still_refused() -> None:
    svc = _service(_library())
    svc.profile = DetectionProfile(
        name='primary',
        detector_model='det-a',
        detector_version='1',
        assigns_class=True,
        input_size=640,
        confidence_floor=0.25,
        letterbox_fill=(114, 0, 0),
    )
    with pytest.raises(RuntimeError, match='one-grey letterbox fill'):
        ingest_engine_plan(svc, library=True)


def test_every_stage_off_stores_the_photo_with_no_analysis() -> None:
    plan = ingest_engine_plan(
        _service(_library('detect', 'embed_frame', 'faces', 'ocr', 'signals')), library=True
    )
    assert plan.branches == ()
    assert plan.detector is None
    assert plan.embed is None
    assert plan.faces is None
    assert plan.ocr is None


def test_a_face_stage_is_dropped_when_the_deployment_has_faces_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    assert 'faces' not in _branches(_library())


def test_previews_ask_the_engine_for_the_large_preview() -> None:
    image = '0' * 32
    plain = ingest_derived_spec(image, previews=False, crops=True)
    with_previews = ingest_derived_spec(image, previews=True, crops=False)
    assert plain.renditions == ('grid_360',)
    assert plain.crops is True
    assert with_previews.renditions == ('grid_360', 'preview_1600')
    assert with_previews.crops is False


def test_a_mobileclip_library_plans_the_mobileclip_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    plan = ingest_engine_plan(_service(_library()), library=True)
    assert plan.embed is not None
    assert plan.embed.model == TritonModelConfig.CLIP_IMAGE_MODEL
    assert plan.crop_embed is not None
    assert plan.crop_embed.model == TritonModelConfig.CLIP_IMAGE_MODEL


def test_a_pe_library_and_a_workspace_plan_their_own_encoders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')
    library = ingest_engine_plan(_service(_library()), library=True)
    workspace_choice = resolve_choice('workspace', preset='full', allowed=faces_switch(True))
    workspace = ingest_engine_plan(_service(curation_recipe(None, workspace_choice)), library=False)
    assert library.embed is not None
    assert library.embed.model == TritonModelConfig.PE_IMAGE_MODEL
    assert workspace.embed is not None
    assert workspace.embed.model == TritonModelConfig.PE_IMAGE_MODEL
    assert 'faces' not in workspace.branches


def test_the_recipe_route_follows_the_kind() -> None:
    assert _library().route == 'library_ingest'
    workspace = curation_recipe(
        None, resolve_choice('workspace', preset='full', allowed=faces_switch(True))
    )
    assert workspace.route == 'curation_ingest'


@pytest.mark.parametrize('kind', ['library', 'workspace'])
def test_every_preset_of_a_kind_is_a_plan_the_route_accepts(kind: ChoiceKind) -> None:
    """Every stage set a preset names resolves to engine branches its route key allows."""
    from src.domain.processing_plan import ALLOWED

    for stages in PRESET_STAGES.values():
        chosen = stages[kind]
        if chosen is None:
            continue
        choice = resolve_choice(kind, stages=chosen, allowed=faces_switch(True))
        recipe = curation_recipe(install_encoder() if kind == 'library' else None, choice)
        assert set(recipe.plan.branches) <= ALLOWED[recipe.route]


def test_a_stage_that_gates_a_python_step_is_read_with_stage() -> None:
    off = _library('clustering', 'region', 'near_duplicates')
    assert not off.stage('clustering')
    assert not off.stage('region')
    assert not off.stage('near_duplicates')
    assert _library().stage('clustering')
    assert not _library().stage('previews')  # full excludes previews
