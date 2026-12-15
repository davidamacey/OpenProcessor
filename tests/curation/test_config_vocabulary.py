"""``GET /config/vocabulary`` (any_domain_plan.md §7.4)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from _curation_app import shared_curation_app
from _detector_repo import write_detector
from fastapi.testclient import TestClient

from src.routers.curation.config_vocabulary import CHOICE_SOURCES


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _reset_caches():
    from src.services.config_store.store import reset_config_stores
    from src.services.detection import profile_registry

    reset_config_stores()
    from _curation_app import mark_config_store_loaded

    mark_config_store_loaded()
    profile_registry._reset_registry_for_tests()
    yield
    reset_config_stores()
    profile_registry._reset_registry_for_tests()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The model repository: ``my_detector`` is an uploaded detector, the others are in the repository too."""
    from src.services.models import detector_catalogue
    from src.services.models.model_control import ModelControlService
    from src.utils.class_names import clear_class_name_cache

    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    clear_class_name_cache()
    state: dict[str, Any] = {'index': [], 'root': tmp_path}

    async def _fake_repo_index(_self: object) -> list[dict]:
        return list(state['index'])

    async def _deployment() -> dict[str, str]:
        return {'my_detector': 'uploaded'}

    monkeypatch.setattr(ModelControlService, 'get_repository_index', _fake_repo_index)
    monkeypatch.setattr(detector_catalogue, 'deployment_models', _deployment)
    add_model(state, 'my_detector')
    return state


def add_model(state: dict[str, Any], name: str, **kwargs: Any) -> None:
    write_detector(state['root'], name, **kwargs)
    state['index'].append({'name': name, 'state': 'READY', 'version': '1'})


@pytest.fixture
def app_client(repo: dict[str, Any]) -> TestClient:
    from src.routers.curation import router as curation_router

    app = shared_curation_app(curation_router)
    return TestClient(app)


def test_vocabulary_shape(app_client: TestClient) -> None:
    r = app_client.get('/curation/projects/default/config/vocabulary')
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) >= {
        'detectors',
        'segmenters',
        'vlm',
        'ocr',
        'model_choices',
        'text_reader_modes',
        'registry_classes',
        'prompt_pack_calls',
        'labels',
        'reprocess',
    }


def test_vocabulary_ocr_lists_have_configured_first(app_client: TestClient) -> None:
    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    assert 'pipeline_models' not in body['ocr']
    assert body['ocr']['det_models'][0]['configured'] is True
    assert body['ocr']['rec_models'][0]['configured'] is True


def test_vocabulary_vlm_no_top_level_model_key(app_client: TestClient) -> None:
    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    assert set(body['vlm']) == {'active', 'endpoints'}
    for entry in body['vlm']['endpoints']:
        assert set(entry) >= {
            'name',
            'source',
            'model',
            'resolved_model',
            'locality',
            'sends_images_externally',
            'status',
            'active',
        }


def test_vocabulary_vlm_absent_when_not_configured(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_VLM_URL', raising=False)
    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    assert body['vlm']['active']['name'] is None
    assert body['vlm']['endpoints'] == []


def test_vocabulary_registry_classes_choice_id_is_name(app_client: TestClient) -> None:
    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    for entry in body['registry_classes']:
        assert entry['choice']['id'] == entry['class_name']


def test_vocabulary_promoted_and_triton_merge(app_client: TestClient) -> None:
    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    names = {d['name'] for d in body['detectors']}
    assert 'my_detector' in names
    entry = next(d for d in body['detectors'] if d['name'] == 'my_detector')
    assert entry['source'] == 'uploaded'
    assert entry['ready'] is True


def _detector_names(client: TestClient, query: str = '') -> set[str]:
    body = client.get(f'/curation/projects/default/config/vocabulary{query}').json()
    return {d['name'] for d in body['detectors']}


def test_another_projects_unshared_model_and_non_detectors_are_not_in_the_vocabulary(
    app_client: TestClient, repo: dict[str, Any], model_registry_fake: Any
) -> None:
    add_model(repo, 'other__private')
    add_model(repo, 'clip_encoder')
    model_registry_fake.promote('other__private', owner='other')

    assert _detector_names(app_client) == {'my_detector'}
    assert _detector_names(app_client, '?include_other_projects=true') == {'my_detector'}


def test_a_model_shared_with_this_project_is_listed_only_with_the_other_projects_flag(
    app_client: TestClient, repo: dict[str, Any], model_registry_fake: Any
) -> None:
    add_model(repo, 'other__shared')
    model_registry_fake.promote('other__shared', owner='other', shared_with=['default'])

    assert _detector_names(app_client) == {'my_detector'}
    names = _detector_names(app_client, '?include_other_projects=true')
    assert names == {'my_detector', 'other__shared'}
    body = app_client.get(
        '/curation/projects/default/config/vocabulary?include_other_projects=true'
    ).json()
    shared = next(d for d in body['detectors'] if d['name'] == 'other__shared')
    assert shared['source'] == 'shared'
    assert shared['choice']['label'].endswith('(shared by other)')


def test_the_projects_own_promotion_is_listed_as_promoted(
    app_client: TestClient, repo: dict[str, Any], model_registry_fake: Any
) -> None:
    add_model(repo, 'default__vans')
    model_registry_fake.promote('default__vans', owner='default')

    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    entry = next(d for d in body['detectors'] if d['name'] == 'default__vans')
    assert entry['source'] == 'promoted'


def test_sixty_five_ready_detectors_list_sixty_four_and_say_more_are_not_listed(
    app_client: TestClient, repo: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.models import detector_catalogue

    names = {f'up{i:03d}': 'uploaded' for i in range(65)}
    for name in names:
        add_model(repo, name)

    async def _many() -> dict[str, str]:
        return names

    monkeypatch.setattr(detector_catalogue, 'deployment_models', _many)
    body = app_client.get('/curation/projects/default/config/vocabulary').json()

    assert len(body['detectors']) == 64
    assert body['more_not_listed'] is True


def test_an_unreadable_manifest_refuses_the_vocabulary_naming_the_model(
    app_client: TestClient, repo: dict[str, Any]
) -> None:
    (repo['root'] / 'my_detector' / '1' / 'model.json').write_text('{broken', encoding='utf-8')

    r = app_client.get('/curation/projects/default/config/vocabulary')

    assert r.status_code == 409, r.text
    detail = r.json()['detail']
    assert detail['error'] == 'model_manifest_unreadable'
    assert detail['model'] == 'my_detector'


def test_choice_sources_resolve_through_the_vocabulary_response(app_client: TestClient) -> None:
    """§7.3: every ``choices_from`` value maps (through CHOICE_SOURCES) to
    a list that actually exists on this response."""
    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    for path in CHOICE_SOURCES.values():
        target: object = body
        for part in path.split('.'):
            assert isinstance(target, dict), f'{path} does not resolve on the vocabulary response'
            assert part in target, f'{path}: missing key {part!r}'
            target = target[part]
        assert isinstance(target, list)
        for entry in target:
            assert 'choice' in entry
            assert 'id' in entry['choice']
            assert 'label' in entry['choice']


def test_prompt_pack_calls_match_reply_key_contract(app_client: TestClient) -> None:
    from src.services.labeling.vlm_prompts import REPLY_KEY_CONTRACT

    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    ids = {c['id'] for c in body['prompt_pack_calls']}
    assert ids == set(REPLY_KEY_CONTRACT)


def test_vocabulary_serves_the_reprocess_block(app_client: TestClient) -> None:
    body = app_client.get('/curation/projects/default/config/vocabulary').json()['reprocess']
    assert {e['id'] for e in body['scopes']} >= {'detect', 'region', 'embed'}
    assert {e['id'] for e in body['lock_reasons']} >= {'human_label', 'validated', 'imported'}
    assert all(e['label'] for e in body['job_statuses'])


def test_a_model_without_classes_is_never_offered_as_a_detector(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detector options of the model-choice table are the models that detect classes: an
    encoder, a face model or an OCR model in the same Triton index is not a detector choice."""
    from src.routers.curation import _models_class_mapping as mapping
    from src.services.models.model_control import ModelControlService
    from src.services.training.model_classes import ModelClass

    async def _repo_index() -> list[dict]:
        return [
            {'name': name, 'state': 'READY', 'version': '1'}
            for name in ('my_detector', 'face_encoder', 'text_reader')
        ]

    async def _classes(name: str) -> list[ModelClass]:
        return [ModelClass(model_id=0, name='person')] if name == 'my_detector' else []

    monkeypatch.setattr(ModelControlService, 'get_repository_index', lambda _self: _repo_index())
    monkeypatch.setattr(mapping, 'model_classes', _classes)
    body = app_client.get('/curation/projects/default/config/vocabulary').json()
    by_role = {row['role']: row for row in body['model_choices']}
    for role in ('detect_model', 'region_detector'):
        assert [c['id'] for c in by_role[role]['choices']] == ['my_detector'], role


def test_an_unreadable_config_store_is_a_503_not_a_stale_vlm_block(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import _vlm_state
    from src.services.config_store import ConfigStoreUnavailableError

    async def unreadable() -> None:
        raise ConfigStoreUnavailableError('the epoch read failed')

    monkeypatch.setattr(_vlm_state, 'refresh_vlm_state', unreadable)
    resp = app_client.get('/curation/projects/default/config/vocabulary')
    assert resp.status_code == 503, resp.text
    assert resp.json()['detail']['error'] == 'config_store_unavailable'
