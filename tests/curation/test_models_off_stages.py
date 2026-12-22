"""A model turned off takes its stages away: the pure stage rules, the switches of a library, the ingest recipe
and the video choice. The processing-choice routes over the same rules are ``test_processing_routes.py``."""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from curation._processing_fakes import FakeSettings, _no_tx
from src.domain import model_sets
from src.domain.processing_choice import resolve_choice, stored_choice, switches_off
from src.domain.stage_choice import SWITCHES, ChoiceError
from src.domain.video_choice import VideoFacts, resolve_video_choice, stored_video_choice
from src.services.curation import stage_switches
from src.services.library.settings import LibraryValues
from tests._fake_args import fake_session
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from src.domain.processing_choice import ProcessingStage
    from src.domain.stage_choice import Switch
    from src.domain.video_choice import VideoStage


OCR_DET = 'paddleocr_det_trt_uint8'
FACE_RECOGNISER = 'arcface_w600k_r50_uint8'


def _stored(off: set[ProcessingStage]) -> frozenset[ProcessingStage]:
    choice = stored_choice('library', None, allowed=SWITCHES, on=SWITCHES, off=frozenset(off))
    assert choice.preset == 'full', 'a stage a model takes away never renames the stored preset'
    return choice.stages


def test_a_stored_choice_leaves_out_the_stages_of_a_model_that_is_off() -> None:
    on = _stored(set())
    assert on - _stored({'ocr'}) == {'ocr'}
    assert on - _stored({'embed_frame', 'near_duplicates'}) == {'embed_frame', 'near_duplicates'}


def test_no_smile_is_scored_while_no_face_is_found() -> None:
    assert _stored(set()) - _stored({'faces'}) == {'faces', 'expressions'}


@pytest.mark.parametrize(('stages', 'at'), [(['detect', 'ocr'], 'ocr'), (['faces'], 'faces')])
def test_a_write_that_names_a_stage_of_a_model_that_is_off_is_refused(
    stages: list[str], at: ProcessingStage
) -> None:
    with pytest.raises(ChoiceError) as refused:
        resolve_choice('library', stages=stages, allowed=SWITCHES, off=frozenset({at}))
    assert (refused.value.reason, refused.value.stage) == ('stage_not_built', at)


def test_a_preset_leaves_out_the_stages_of_a_model_that_is_off() -> None:
    choice = resolve_choice('library', preset='full', allowed=SWITCHES, off=frozenset({'ocr'}))
    assert choice.preset == 'full'
    assert 'ocr' not in choice.stages
    assert 'faces' in choice.stages


def test_a_workspace_loses_its_faces_switch_with_its_own_face_stage_only() -> None:
    assert switches_off('workspace', frozenset({'faces'})) == frozenset()
    assert switches_off('workspace', frozenset({'face_traits'})) == {'faces'}
    assert switches_off('library', frozenset({'faces', 'plates'})) == {'faces', 'plates'}


def test_the_default_detector_being_off_never_takes_detection_away() -> None:
    """The model that detects is the one a profile or the deployment names, and the one in use cannot be turned off."""
    assert model_sets.stages_off(['yolo26_small_trt'], encoder='pe') == frozenset()
    assert model_sets.stages_off([OCR_DET], encoder='pe') == {'ocr', 'plates'}


async def _switches(
    monkeypatch: pytest.MonkeyPatch, values: LibraryValues | None, *off: str
) -> stage_switches.Switches:
    async def raw(_session: Any, _project: Any) -> str:
        return 'raw'

    monkeypatch.setattr(stage_switches, 'project_mode', raw)
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    monkeypatch.delenv('OP_PLATE_TEXT_MAX_MODE', raising=False)
    serve_models_off(monkeypatch, *off)
    return await stage_switches.switches(fake_session(), uuid.uuid4(), values)


@pytest.mark.asyncio
async def test_the_plate_switch_goes_with_the_plate_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    faces: frozenset[Switch] = frozenset({'faces'})
    off = await _switches(monkeypatch, LibraryValues(), 'plate_detector', 'plate_reader')
    assert (off.allowed, off.on) == (faces, faces)
    assert off.off == {'plates'}
    on = await _switches(monkeypatch, LibraryValues())
    assert (on.allowed, on.on) == (SWITCHES, SWITCHES)
    assert not on.off


@pytest.mark.asyncio
async def test_a_library_and_a_workspace_lose_the_faces_their_own_stage_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = await _switches(monkeypatch, LibraryValues(), FACE_RECOGNISER)
    assert 'faces' not in library.allowed
    workspace = await _switches(monkeypatch, None, FACE_RECOGNISER)
    assert workspace.allowed == {'faces'}, 'a workspace finds faces and makes no face vector'


@pytest.mark.asyncio
async def test_the_encoder_of_the_library_says_which_models_it_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pe = await _switches(monkeypatch, LibraryValues(encoder='pe'), 'pe_image_encoder')
    assert 'embed_frame' in pe.off
    clip = await _switches(monkeypatch, LibraryValues(encoder='mobileclip'), 'pe_image_encoder')
    assert 'embed_frame' not in clip.off


@pytest.mark.asyncio
async def test_a_library_ingest_with_text_off_plans_no_text_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recipe of an upload: the stored choice is not rewritten, the OCR branch and its models are left out."""
    from src.config import CurationConfig
    from src.config.project_context import bind_project
    from src.config.projects import new_project_record
    from src.domain import frame_engine_wire as wire
    from src.services import engine_inference
    from src.services.curation import ingest_library_settings, processing_store

    class Session:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    repo = FakeSettings()
    monkeypatch.setattr(processing_store.settings_repo, 'get_settings', repo.get_settings)
    monkeypatch.setattr(processing_store, 'project_tx', _no_tx)
    monkeypatch.setattr(ingest_library_settings, 'async_session_factory', lambda: Session)

    async def raw(_session: Any, _project: Any) -> str:
        return 'raw'

    monkeypatch.setattr(stage_switches, 'project_mode', raw)
    record = dataclasses.replace(
        new_project_record('lib', CurationConfig()), kind='library', id=uuid.uuid4(), lock_key=9
    )

    async def planned(*off: str) -> tuple[tuple[str, ...], bool]:
        serve_models_off(monkeypatch, *off)
        recipe = await ingest_library_settings.project_recipe()
        detector = wire.DetectorSpec(model_sets.DEFAULT_DETECTOR_MODEL, 640, 114)
        models = engine_inference.plan_models(
            engine_inference.engine_plan(list(recipe.plan.branches), detector=detector)
        )
        return models, recipe.runs_text()

    with bind_project(record):
        models, runs_text = await planned()
        assert OCR_DET in models
        assert runs_text
        models, runs_text = await planned(OCR_DET)
    assert not {OCR_DET, 'paddleocr_rec_trt_uint8'} & set(models)
    assert not runs_text
    assert repo.writes == []


def _facts(*off: VideoStage) -> VideoFacts:
    return VideoFacts(
        default_detector='det',
        detectors={'det': ('person', 'car')},
        not_detect=frozenset(),
        pose_installed=False,
        segmenter_configured=False,
        off=frozenset(off),
    )


def test_a_video_leaves_out_the_stages_of_a_model_that_is_off() -> None:
    choice = stored_video_choice(None, allowed=SWITCHES, on=SWITCHES, facts=_facts('ocr'))
    assert choice.preset == 'full'
    assert 'ocr' not in choice.stages
    assert 'detect' in choice.stages


def test_a_video_write_that_names_a_stage_of_a_model_that_is_off_is_refused() -> None:
    with pytest.raises(ChoiceError) as refused:
        resolve_video_choice(stages=['ocr'], allowed=SWITCHES, facts=_facts('ocr'))
    assert (refused.value.reason, refused.value.stage) == ('stage_not_built', 'ocr')
    chosen = resolve_video_choice(preset='full', allowed=SWITCHES, facts=_facts('ocr'))
    assert 'ocr' not in chosen.stages
