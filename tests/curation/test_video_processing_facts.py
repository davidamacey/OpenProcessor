"""What the video choice is checked against (plan 13, card VC1): which detectors are offered, which of them are
installed and detect boxes, their class names, and whether the segmenter is configured. The model repository, the ingest
profile and the environment are replaced by fixed answers; the rules that use the facts are ``tests/test_video_choice.py``."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.curation import video_processing_facts as facts_module
from src.services.models.suppression import ModelHeadError


CLASSES = {
    'a_trt': {1: 'car', 0: 'person'},
    'b_trt': {0: 'plate'},
}


def _profiles(*models: str) -> Any:
    return SimpleNamespace(detectors=tuple(SimpleNamespace(detector_model=m) for m in models))


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The repository: ``a_trt`` and ``b_trt`` detect boxes, ``pose_trt`` is another task, ``no_manifest`` has no
    manifest, everything else is not there. The photo default detector is ``yolo_photo``."""
    state: dict[str, Any] = {'profiles': _profiles(), 'segmenter': None}

    async def head_of(name: str) -> object:
        if name == 'broken_json':
            raise json.JSONDecodeError('Expecting value', '{', 0)
        if name == 'broken_keys':
            raise KeyError('conf')
        if name == 'odd_code':
            raise ModelHeadError('something_new', 'a code this service does not know')
        if name in CLASSES:
            return object()
        if name == 'pose_trt':
            raise ModelHeadError('not_a_box_detector', 'is a pose model')
        if name == 'no_manifest':
            raise ModelHeadError('model_not_native', 'no manifest')
        if name == 'bad name!':
            raise ValueError(name)
        raise ModelHeadError('model_not_found', 'not in the repository')

    monkeypatch.setattr(facts_module, 'head_of', head_of)
    monkeypatch.setattr(facts_module, 'get_class_names', lambda name: CLASSES[name])
    monkeypatch.setattr(facts_module, 'project_ingest_profiles', lambda: state['profiles'])
    monkeypatch.setattr(facts_module, 'video_object_model', lambda: 'a_trt')
    monkeypatch.setattr(facts_module.TritonModelConfig, 'YOLO_MODEL', 'yolo_photo')
    monkeypatch.setattr(facts_module, 'first_segmenter_url', lambda: state['segmenter'])
    return state


def test_the_server_default_comes_first_then_the_photo_default_then_the_profile_without_repeats(
    world: dict[str, Any],
) -> None:
    world['profiles'] = _profiles('b_trt', 'a_trt', 'b_trt', '')
    assert facts_module.candidate_detectors() == ('a_trt', 'yolo_photo', 'b_trt')


def test_no_more_than_eight_detectors_are_offered(world: dict[str, Any]) -> None:
    world['profiles'] = _profiles(*(f'm{i}' for i in range(20)))
    offered = facts_module.candidate_detectors()
    assert len(offered) == facts_module.MAX_VIDEO_DETECTORS == 8
    assert offered[:2] == ('a_trt', 'yolo_photo')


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

    monkeypatch.setattr(facts_module, 'project_ingest_profiles', unresolved)
    with pytest.raises(IngestProfileUnresolvedError):
        asyncio.run(facts_module.gather())


@pytest.mark.parametrize('model', ['broken_json', 'broken_keys', 'odd_code'])
def test_a_manifest_that_cannot_be_read_refuses_naming_the_model(
    world: dict[str, Any], model: str
) -> None:
    world['profiles'] = _profiles(model)
    with pytest.raises(facts_module.ModelUnreadableError) as err:
        asyncio.run(facts_module.gather())
    assert err.value.model == model


def test_only_a_manifest_that_says_another_task_makes_a_model_not_a_detector(
    world: dict[str, Any],
) -> None:
    world['profiles'] = _profiles('pose_trt', 'no_manifest', 'missing')
    facts = asyncio.run(facts_module.gather())
    assert facts.not_detect == {'pose_trt'}
