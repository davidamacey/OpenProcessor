"""The ``/ingest_profiles*`` config axis: CRUD lifecycle, validation, the frame engine
activation gate, rollback, clone, schema."""

from __future__ import annotations

from typing import Any

import pytest
from _curation_app import shared_curation_app
from fastapi.testclient import TestClient

from curation._ingest_profile_world import Pool, body


PREFIX = '/curation/projects/default/ingest_profiles'


@pytest.fixture(autouse=True)
def _reset_caches():
    from src.services.config_store.store import reset_config_stores

    reset_config_stores()
    yield
    reset_config_stores()


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> Pool:
    fake_pool = Pool()
    monkeypatch.setattr('src.app.resources.get_async_model_pool', lambda: fake_pool)
    fake_pool.serve_control(monkeypatch)
    return fake_pool


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, pool: Pool) -> TestClient:

    from src.routers.curation import router as curation_router

    del pool
    app = shared_curation_app(curation_router)
    return TestClient(app)


def _codes(resp: Any, key: str = 'errors') -> list[str]:
    return [i['code'] for i in resp.json()['detail']['report'][key]]


def test_full_lifecycle(client: TestClient) -> None:
    r = client.post(PREFIX, json={'name': 'birds', 'description': 'd1', 'body': body()})
    assert r.status_code == 201, r.text
    assert r.json()['revision'] == 1
    assert r.json()['body']['detectors'][0]['version'] == '1'

    r = client.put(f'{PREFIX}/birds', json={'expected_revision': 0, 'body': body()})
    assert r.status_code == 409
    assert r.json()['detail']['error'] == 'revision_conflict'
    r = client.put(
        f'{PREFIX}/birds',
        json={'expected_revision': 1, 'body': body(primary={'confidence_floor': 0.6})},
    )
    assert r.status_code == 200, r.text
    assert r.json()['revision'] == 2
    revisions = client.get(f'{PREFIX}/birds/revisions').json()['revisions']
    assert [x['revision'] for x in revisions] == [2, 1]
    first = client.get(f'{PREFIX}/birds/revisions/1').json()
    assert first['body']['detectors'][0]['confidence_floor'] is None

    r = client.post(f'{PREFIX}/birds/activate', json={})
    assert r.status_code == 200, r.text
    assert r.json()['active'] == {'name': 'birds', 'revision': 2, 'display_name': 'Birds'}
    assert r.json()['axis'] == 'ingest_profile'
    assert client.get(PREFIX).json()['active']['name'] == 'birds'

    r = client.delete(f'{PREFIX}/birds', params={'expected_revision': 2})
    assert r.status_code == 409
    assert r.json()['detail']['error'] == 'in_use'

    active = client.get(f'{PREFIX}/active').json()['active']
    r = client.post(f'{PREFIX}/deactivate', json={'expected_active': active})
    assert r.json()['active']['name'] is None
    assert client.delete(f'{PREFIX}/birds', params={'expected_revision': 2}).status_code == 204
    assert client.get(f'{PREFIX}/birds').status_code == 404


def test_activate_then_rollback(client: TestClient) -> None:
    client.post(PREFIX, json={'name': 'one', 'body': body('m1')})
    client.post(PREFIX, json={'name': 'two', 'body': body('m2')})
    client.post(f'{PREFIX}/one/activate', json={})
    active = client.get(f'{PREFIX}/active').json()['active']
    client.post(f'{PREFIX}/two/activate', json={'expected_active': active})
    active = client.get(f'{PREFIX}/active').json()['active']
    r = client.post(f'{PREFIX}/active/rollback', json={'expected_active': active})
    assert r.status_code == 200, r.text
    assert r.json()['active']['name'] == 'one'


def test_rollback_with_nothing_previous_is_409(client: TestClient) -> None:
    r = client.post(f'{PREFIX}/active/rollback', json={})
    assert r.status_code == 409
    assert r.json()['detail']['error'] == 'no_previous'


def test_activation_requires_a_servable_model_and_force_does_not_bypass(
    client: TestClient, pool: Pool
) -> None:
    client.post(PREFIX, json={'name': 'birds', 'body': body()})
    pool.ready['birds'] = False
    r = client.post(f'{PREFIX}/birds/activate', json={'force': True})
    assert r.status_code == 422
    assert _codes(r) == ['detector_model_not_ready']
    assert client.get(f'{PREFIX}/active').json()['active']['name'] is None

    pool.ready['birds'] = True
    pool.outputs['birds'] = ['num_dets', 'det_boxes', 'det_scores', 'det_classes']
    r = client.post(f'{PREFIX}/birds/activate', json={})
    assert r.status_code == 422
    assert _codes(r) == ['detector_model_unusable']


def test_a_detector_that_loads_on_its_next_use_activates_and_nothing_loads_it(
    client: TestClient, pool: Pool
) -> None:
    client.post(PREFIX, json={'name': 'birds', 'body': body()})
    pool.ready['birds'] = False
    pool.reasons['birds'] = 'unloaded'
    r = client.post(f'{PREFIX}/birds/activate', json={})
    assert r.status_code == 200, r.text
    assert client.get(f'{PREFIX}/active').json()['active']['name'] == 'birds'
    assert pool.metadata_reads == [], 'a metadata read loads the model'


@pytest.mark.parametrize(
    ('outputs', 'shape'),
    [(['num_dets', 'det_boxes'], (-1, 300, 6)), (['output0'], (-1, 5, 8400))],
)
def test_an_unloaded_detector_is_still_checked_for_the_fused_output(
    client: TestClient, pool: Pool, outputs: list[str], shape: tuple[int, ...]
) -> None:
    client.post(PREFIX, json={'name': 'birds', 'body': body()})
    pool.ready['birds'] = False
    pool.reasons['birds'] = 'unloaded'
    pool.outputs['birds'] = outputs
    pool.shapes['birds'] = shape
    r = client.post(f'{PREFIX}/birds/activate', json={'force': True})
    assert r.status_code == 422
    assert _codes(r) == ['detector_model_unusable']


def test_a_primary_whose_output0_is_not_the_fused_tensor_is_refused_with_the_upload_again_message(
    client: TestClient, pool: Pool
) -> None:
    client.post(PREFIX, json={'name': 'birds', 'body': body()})
    pool.shapes['birds'] = (-1, 5, 8400)
    r = client.post(f'{PREFIX}/birds/activate', json={'force': True})
    assert r.status_code == 422
    assert _codes(r) == ['detector_model_unusable']
    message = r.json()['detail']['report']['errors'][0]['message']
    assert 'upload the model again' in message
    assert './openprocessor export' not in message
    assert client.get(f'{PREFIX}/active').json()['active']['name'] is None


def test_a_primary_serving_the_fused_tensor_activates(client: TestClient, pool: Pool) -> None:
    client.post(PREFIX, json={'name': 'birds', 'body': body()})
    pool.shapes['birds'] = (300, 6)
    assert client.post(f'{PREFIX}/birds/activate', json={}).status_code == 200


def test_a_later_detector_is_checked_against_the_same_output_contract_as_the_main(
    client: TestClient, pool: Pool
) -> None:
    both = {'detectors': [{'model': 'birds'}, {'model': 'cls'}]}
    assert client.post(PREFIX, json={'name': 'both', 'body': both}).status_code == 201
    pool.outputs['cls'] = ['num_dets']
    r = client.post(f'{PREFIX}/both/activate', json={})
    assert r.status_code == 422
    assert [i['field'] for i in r.json()['detail']['report']['errors']] == ['detectors[1].model']
    pool.outputs['cls'] = ['output0']
    assert client.post(f'{PREFIX}/both/activate', json={}).status_code == 200


def test_a_pool_that_cannot_be_reached_blocks_activation_unless_forced(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _down() -> Any:
        msg = 'no pool'
        raise RuntimeError(msg)

    monkeypatch.setattr('src.app.resources.get_async_model_pool', _down)
    client.post(PREFIX, json={'name': 'birds', 'body': body()})
    r = client.post(f'{PREFIX}/birds/activate', json={})
    assert r.status_code == 422
    assert _codes(r) == ['frame_engine_unreachable']
    assert r.json()['detail']['report']['force_allowed'] is True
    # an outage may be stale: force bypasses it, and only it
    assert client.post(f'{PREFIX}/birds/activate', json={'force': True}).status_code == 200


def test_save_accepts_a_model_that_is_not_loaded_yet(client: TestClient, pool: Pool) -> None:
    pool.default_ready = False
    assert client.post(PREFIX, json={'name': 'later', 'body': body()}).status_code == 201


def test_names_and_bodies_are_validated(client: TestClient) -> None:
    r = client.post(PREFIX, json={'name': 'Bad Name', 'body': body()})
    assert r.status_code == 422
    assert _codes(r) == ['ingest_profile_name_invalid']
    r = client.post(PREFIX, json={'name': 'off', 'body': body()})
    assert 'ingest_profile_name_reserved' in _codes(r)
    client.post(PREFIX, json={'name': 'birds', 'body': body()})
    assert client.post(PREFIX, json={'name': 'birds', 'body': body()}).status_code == 409
    r = client.post(
        PREFIX, json={'name': 'x1', 'body': {'detectors': [{'model': 'm', 'extra': 1}]}}
    )
    assert r.status_code == 422
    small = {'detectors': [{'model': 'm', 'input_size': 8}]}
    assert client.post(PREFIX, json={'name': 'x2', 'body': small}).status_code == 422


def test_templates_are_read_only_and_cloneable(client: TestClient) -> None:
    listing = client.get(PREFIX, params={'include_templates': True}).json()
    assert 'coco80' in [t['name'] for t in listing['templates']]
    put = client.put(f'{PREFIX}/coco80', json={'expected_revision': 0, 'body': body()})
    assert put.status_code == 403
    assert client.post(f'{PREFIX}/coco80/activate', json={}).status_code == 403
    cloned = client.post(f'{PREFIX}/coco80/clone', json={'new_name': 'mine'})
    assert cloned.status_code == 201, cloned.text
    assert cloned.json()['body']['detectors'][0]['model'] == 'yolo26_small_trt'
    assert client.post(f'{PREFIX}/mine/activate', json={}).status_code == 200


def test_validate_route_and_schema(client: TestClient, pool: Pool) -> None:
    pool.ready['birds'] = False
    ok = client.post(f'{PREFIX}/validate', json={'name': 'birds', 'body': body()})
    assert ok.json()['ok'] is True
    gated = client.post(
        f'{PREFIX}/validate', params={'for_activation': True}, json={'body': body()}
    )
    assert gated.json()['ok'] is False
    fields = client.get(f'{PREFIX}/schema').json()['fields']
    assert {f['scope'] for f in fields} == {'main', 'later'}
    assert {f['field'] for f in fields} >= {'model', 'confidence_floor', 'batch_limit'}
    assert 'output' not in {f['field'] for f in fields}, 'every detector answers fused rows'


def test_the_schema_serves_the_detector_cap(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import get_curation_config

    assert client.get(f'{PREFIX}/schema').json()['max_detectors'] == (
        get_curation_config().ingest_max_detectors
    )


# --- the detector list ---------------------------------------------------------


def _detectors(*models: str, **first: Any) -> dict[str, Any]:
    return {'detectors': [{'model': m, **(first if i == 0 else {})} for i, m in enumerate(models)]}


def test_the_old_primary_and_secondary_names_are_refused(client: TestClient) -> None:
    old = {'primary': {'model': 'm'}, 'secondary': {'model': 'n'}}
    assert client.post(PREFIX, json={'name': 'old', 'body': old}).status_code == 422
    mixed = {**body(), 'primary': {'model': 'm'}}
    assert client.post(PREFIX, json={'name': 'mixed', 'body': mixed}).status_code == 422
    assert client.post(PREFIX, json={'name': 'none', 'body': {'detectors': []}}).status_code == 422


def test_the_list_round_trips_and_the_summaries_name_the_first_two(client: TestClient) -> None:
    listed = {
        'detectors': [
            {'model': 'birds', 'input_size': 320},
            {'model': 'cls'},
            {'model': 'cars', 'confidence_floor': 0.7},
        ]
    }
    created = client.post(PREFIX, json={'name': 'trio', 'body': listed})
    assert created.status_code == 201, created.text
    stored = created.json()['body']['detectors']
    assert [d['model'] for d in stored] == ['birds', 'cls', 'cars']
    assert all('output' not in d for d in stored)
    assert stored[0]['input_size'] == 320
    assert stored[2]['confidence_floor'] == 0.7
    row = next(p for p in client.get(PREFIX).json()['profiles'] if p['name'] == 'trio')
    assert row['models'] == ['birds', 'cls', 'cars']


def test_a_list_of_one_has_no_secondary_summary(client: TestClient) -> None:
    client.post(PREFIX, json={'name': 'solo', 'body': body()})
    row = next(p for p in client.get(PREFIX).json()['profiles'] if p['name'] == 'solo')
    assert row['models'] == ['birds']


def test_the_cap_a_duplicate_and_an_at_sign_are_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        'src.services.config_store.ingest_profile_validation.get_curation_config',
        lambda: SimpleNamespace(ingest_max_detectors=2),
    )
    r = client.post(PREFIX, json={'name': 'big', 'body': _detectors('a', 'b', 'c')})
    assert r.status_code == 422
    errors = r.json()['detail']['report']['errors']
    assert [e['code'] for e in errors] == ['ingest_profile_field_invalid']
    assert 'at most 2' in errors[0]['message']
    assert 'OP_INGEST_MAX_DETECTORS' in errors[0]['message']
    assert (
        client.post(PREFIX, json={'name': 'two', 'body': _detectors('a', 'b')}).status_code == 201
    )

    r = client.post(PREFIX, json={'name': 'dup', 'body': _detectors('a', 'a')})
    errors = r.json()['detail']['report']['errors']
    assert [(e['code'], e['field']) for e in errors] == [
        ('ingest_profile_field_invalid', 'detectors[1].model')
    ]

    r = client.post(PREFIX, json={'name': 'at', 'body': _detectors('a@2')})
    errors = r.json()['detail']['report']['errors']
    assert [(e['code'], e['field']) for e in errors] == [
        ('ingest_profile_field_invalid', 'detectors[0].model')
    ]
    r = client.post(PREFIX, json={'name': 'atv', 'body': _detectors('a', version='x@y')})
    assert [e['field'] for e in r.json()['detail']['report']['errors']] == ['detectors[0].version']


def test_a_later_fused_entry_activates_when_its_model_serves_the_fused_tensor(
    client: TestClient, pool: Pool
) -> None:
    client.post(PREFIX, json={'name': 'two_fused', 'body': _detectors('birds', 'cars')})
    pool.shapes['cars'] = (300, 6)
    assert client.post(f'{PREFIX}/two_fused/activate', json={}).status_code == 200
    # the same model is refused when it serves the raw tensor, not the fused one
    pool.shapes['cars'] = (-1, 5, 8400)
    r = client.post(f'{PREFIX}/two_fused/activate', json={'force': True})
    assert r.status_code == 422
    assert [i['field'] for i in r.json()['detail']['report']['errors']] == ['detectors[1].model']


# --- served cost and main-change sentences ----------------------------------------


def test_the_cost_is_served_by_validate_and_by_the_read(client: TestClient) -> None:
    solo = client.post(f'{PREFIX}/validate', json={'body': body()}).json()
    assert solo['model_calls_per_photo'] == 1
    assert 'one model call' in solo['cost_sentence']
    trio = {'detectors': [{'model': 'birds'}, {'model': 'cls'}, {'model': 'cars'}]}
    sent = client.post(f'{PREFIX}/validate', json={'body': trio}).json()
    assert sent['model_calls_per_photo'] == 3
    assert '3 model calls' in sent['cost_sentence']
    assert 'adds its own objects' in sent['cost_sentence']
    created = client.post(PREFIX, json={'name': 'trio', 'body': trio}).json()
    read = client.get(f'{PREFIX}/trio').json()
    for doc in (created, read):
        assert doc['model_calls_per_photo'] == 3
        assert doc['cost_sentence'] == sent['cost_sentence']


def test_a_new_first_detector_gets_the_main_change_sentence(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'env_model')
    other = client.post(f'{PREFIX}/validate', json={'body': body('birds')}).json()
    sentence = other['main_change_sentence']
    assert sentence.startswith('The first detector keeps the object ids photos already have.')
    assert 'found by env_model@1;' in sentence
    same = client.post(f'{PREFIX}/validate', json={'body': body('env_model')}).json()
    assert same['main_change_sentence'] is None
    later = {'detectors': [{'model': 'env_model'}, {'model': 'birds'}]}
    kept = client.post(f'{PREFIX}/validate', json={'body': later}).json()
    assert kept['main_change_sentence'] is None


def test_the_active_profile_is_the_reference_and_activation_warns_too(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'env_model')
    client.post(PREFIX, json={'name': 'birds', 'body': body('birds')})
    client.post(PREFIX, json={'name': 'boats', 'body': body('boats')})
    first = client.post(f'{PREFIX}/birds/activate', json={})
    assert 'env_model@1' in first.json()['main_change_sentence']
    assert client.get(f'{PREFIX}/birds').json()['main_change_sentence'] is None
    boats = client.get(f'{PREFIX}/boats').json()['main_change_sentence']
    assert 'birds@1' in boats
    assert 'env_model' not in boats
