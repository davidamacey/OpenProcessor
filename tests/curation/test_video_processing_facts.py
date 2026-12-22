"""What the video choice is checked against (plan 13, card VC1): which detectors are offered, which of them are
installed and detect boxes, their class names, and whether the segmenter is configured. The model repository, the ingest
profile and the environment are replaced by fixed answers; the rules that use the facts are ``tests/test_video_choice.py``."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from _detector_repo import write_detector

from src.services.curation import stage_switches, video_processing_facts as facts_module
from src.services.models import detector_catalogue
from src.services.models.detector_catalogue import MAX_OFFERED_DETECTORS, ModelUnreadableError
from src.services.models.model_control import ModelControlService
from src.services.models.suppression import ModelHeadError
from src.utils.class_names import clear_class_name_cache
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from pathlib import Path


def _profiles(*models: str) -> Any:
    return SimpleNamespace(detectors=tuple(SimpleNamespace(detector_model=m) for m in models))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The repository: ``a_trt`` and ``b_trt`` detect boxes, ``pose_trt`` is another task, ``no_manifest`` has no
    manifest, everything else is not there. The video default is ``a_trt``, the photo default ``yolo_photo``; the
    deployment holds no model rows of its own and the engine lists every model that is in the folder."""
    state: dict[str, Any] = {
        'profiles': _profiles(),
        'segmenter': None,
        'rows': {},
        'root': tmp_path,
    }
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    clear_class_name_cache()
    write_detector(tmp_path, 'a_trt', ('person', 'car'))
    write_detector(tmp_path, 'b_trt', ('plate',))
    write_detector(tmp_path, 'pose_trt', task='pose')
    (tmp_path / 'no_manifest' / '1').mkdir(parents=True)

    async def index(_self: object) -> list[dict[str, str]]:
        return [
            {'name': p.name, 'version': '1', 'state': 'READY'}
            for p in sorted(tmp_path.iterdir())
            if p.is_dir()
        ]

    async def rows() -> dict[str, str]:
        return dict(state['rows'])

    monkeypatch.setattr(ModelControlService, 'get_repository_index', index)
    monkeypatch.setattr(detector_catalogue, 'deployment_models', rows)
    monkeypatch.setattr(detector_catalogue, 'project_ingest_profiles', lambda: state['profiles'])
    monkeypatch.setattr(detector_catalogue, 'video_object_model', lambda: 'a_trt')
    monkeypatch.setattr(detector_catalogue.TritonModelConfig, 'YOLO_MODEL', 'yolo_photo')
    monkeypatch.setattr(facts_module, 'first_segmenter_url', lambda: state['segmenter'])
    serve_models_off(monkeypatch)

    async def core_encoder_library() -> None:
        return None

    monkeypatch.setattr(stage_switches, 'project_encoder', core_encoder_library)
    return state


def test_the_facts_name_the_video_stages_of_a_model_that_is_off(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert asyncio.run(facts_module.gather()).off == frozenset()
    serve_models_off(monkeypatch, 'paddleocr_rec_trt_uint8', 'plate_detector')

    # plates is a video stage too, so the plate detector takes it beside the text reading
    assert asyncio.run(facts_module.gather()).off == {'ocr', 'plates'}


def test_the_offer_is_the_catalogue_with_the_server_default_first(world: dict[str, Any]) -> None:
    write_detector(world['root'], 'yolo_photo', ('car',))
    world['profiles'] = _profiles('b_trt', 'a_trt', 'b_trt', '')

    facts = asyncio.run(facts_module.gather())

    assert list(facts.detectors) == ['a_trt', 'b_trt', 'yolo_photo']
    assert facts.default_detector == 'a_trt'


def test_an_uploaded_detector_is_offered_for_video_without_an_ingest_profile(
    world: dict[str, Any],
) -> None:
    write_detector(world['root'], 'plates_v1', ('plate',))
    world['rows']['plates_v1'] = 'uploaded'

    facts = asyncio.run(facts_module.gather())

    assert dict(facts.detectors)['plates_v1'] == ('plate',)


def test_a_model_in_the_repository_that_is_in_no_allowed_set_is_not_offered(
    world: dict[str, Any],
) -> None:
    write_detector(world['root'], 'other__private')

    facts = asyncio.run(facts_module.gather())

    assert 'other__private' not in facts.detectors
    assert 'other__private' not in facts.not_detect


def test_a_promotion_shared_with_the_project_is_always_offered_for_video(
    world: dict[str, Any], model_registry_fake: Any
) -> None:
    write_detector(world['root'], 'other__shared')
    model_registry_fake.promote('other__shared', owner='other', shared_with=['default'])

    assert 'other__shared' in asyncio.run(facts_module.gather()).detectors


def test_more_detectors_than_the_bound_are_cut_and_the_facts_say_so(world: dict[str, Any]) -> None:
    for i in range(MAX_OFFERED_DETECTORS + 1):
        write_detector(world['root'], f'up{i:03d}')
        world['rows'][f'up{i:03d}'] = 'uploaded'

    facts = asyncio.run(facts_module.gather())

    assert len(facts.detectors) == MAX_OFFERED_DETECTORS == 64
    assert next(iter(facts.detectors)) == 'a_trt'
    assert facts.more_detectors_not_listed is True


def test_the_facts_and_the_vocabulary_offer_the_same_set_for_the_same_project(
    world: dict[str, Any], model_registry_fake: Any
) -> None:
    write_detector(world['root'], 'plates_v1')
    world['rows']['plates_v1'] = 'uploaded'
    write_detector(world['root'], 'other__shared')
    model_registry_fake.promote('other__shared', owner='other', shared_with=['default'])

    facts = asyncio.run(facts_module.gather())
    catalogue = asyncio.run(detector_catalogue.detector_catalogue(include_shared=True))

    assert list(facts.detectors) == [e.name for e in catalogue.entries]


def test_an_installed_box_detector_has_its_class_names_in_id_order(world: dict[str, Any]) -> None:
    world['profiles'] = _profiles('b_trt')
    facts = asyncio.run(facts_module.gather())
    assert dict(facts.detectors) == {'a_trt': ('person', 'car'), 'b_trt': ('plate',)}
    assert facts.default_detector == 'a_trt'


def test_a_model_of_another_task_is_known_but_never_offered_as_a_detector(
    world: dict[str, Any],
) -> None:
    world['profiles'] = _profiles('pose_trt')
    facts = asyncio.run(facts_module.gather())
    assert 'pose_trt' not in facts.detectors
    assert facts.not_detect == {'pose_trt'}


def test_a_model_that_is_not_installed_or_not_served_is_in_neither_set(
    world: dict[str, Any],
) -> None:
    world['profiles'] = _profiles('no_manifest', 'missing', 'bad name!')
    facts = asyncio.run(facts_module.gather())
    assert set(facts.detectors) == {'a_trt'}
    assert facts.not_detect == frozenset()


def test_the_segmenter_is_configured_when_a_url_is_set_and_pose_has_no_model_yet(
    world: dict[str, Any],
) -> None:
    assert asyncio.run(facts_module.gather()).segmenter_configured is False
    world['segmenter'] = 'http://segmenter:4611'
    facts = asyncio.run(facts_module.gather())
    assert (facts.segmenter_configured, facts.pose_installed) == (True, False)


def test_an_unresolved_ingest_profile_refuses_instead_of_guessing(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation.ingest_detector import IngestProfileUnresolvedError

    def unresolved() -> Any:
        raise IngestProfileUnresolvedError('not loaded')

    monkeypatch.setattr(detector_catalogue, 'project_ingest_profiles', unresolved)
    with pytest.raises(IngestProfileUnresolvedError):
        asyncio.run(facts_module.gather())


def _break(world: dict[str, Any], model: str, text: str) -> None:
    write_detector(world['root'], model)
    (world['root'] / model / '1' / 'model.json').write_text(text, encoding='utf-8')
    world['rows'][model] = 'uploaded'


@pytest.mark.parametrize(
    ('model', 'text'),
    [
        ('broken_json', '{not json'),
        ('broken_keys', json.dumps({'task': 'detect', 'spec': {'postprocess': {'kind': 'nms'}}})),
    ],
)
def test_a_manifest_that_cannot_be_read_refuses_naming_the_model(
    world: dict[str, Any], model: str, text: str
) -> None:
    _break(world, model, text)
    with pytest.raises(ModelUnreadableError) as err:
        asyncio.run(facts_module.gather())
    assert err.value.model == model


def test_a_refusal_code_this_service_does_not_know_is_an_unreadable_manifest(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def odd(_name: str) -> object:
        raise ModelHeadError('something_new', 'a code this service does not know')

    monkeypatch.setattr(detector_catalogue, 'head_of', odd)
    with pytest.raises(ModelUnreadableError) as err:
        asyncio.run(facts_module.gather())
    assert err.value.model == 'a_trt'


def test_only_a_manifest_that_says_another_task_makes_a_model_not_a_detector(
    world: dict[str, Any],
) -> None:
    world['profiles'] = _profiles('pose_trt', 'no_manifest', 'missing')
    facts = asyncio.run(facts_module.gather())
    assert facts.not_detect == {'pose_trt'}


def test_a_detector_that_is_turned_off_is_not_offered_for_video(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    world['profiles'] = _profiles('b_trt')
    assert list(asyncio.run(facts_module.gather()).detectors) == ['a_trt', 'b_trt']
    serve_models_off(monkeypatch, 'b_trt')

    assert list(asyncio.run(facts_module.gather()).detectors) == ['a_trt']
