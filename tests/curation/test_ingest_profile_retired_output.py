"""A stored ingest profile that still says ``"output": "raw"`` (retired in 0069) is listed as
invalid with the reason, never fails the list, and is refused where it would be used."""

from __future__ import annotations

from typing import Any

import pytest
from _class_registry_fake import InMemoryRegistry
from config_store.memory_config import current as memory_config_now
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation._ingest_profile_world import Pool, body
from src.services.config_store.store import reset_config_stores


BASE = '/curation/projects/default'


@pytest.fixture(autouse=True)
def _reset_caches():
    reset_config_stores()
    yield
    reset_config_stores()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Any):
    registry = InMemoryRegistry()
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'env_model')
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    monkeypatch.setattr('src.routers.curation.get_class_registry', lambda: registry)
    monkeypatch.setattr('src.routers.curation.ingest_policy.get_class_registry', lambda: registry)
    monkeypatch.setattr('src.app.resources.get_async_triton_pool', Pool)

    from _curation_app import mount_curation_routers

    app = FastAPI()
    mount_curation_routers(app)
    with TestClient(app) as test_client:
        yield test_client


def _store_raw_profile(client: TestClient, name: str) -> None:
    created = client.post(f'{BASE}/ingest_profiles', json={'name': name, 'body': body('birds')})
    assert created.status_code == 201, created.text
    memory = memory_config_now()
    doc = next(d for d in memory.docs.values() if d.kind == 'ingest_profile' and d.name == name)
    doc.revisions[doc.current]['body'] = {'detectors': [{'model': 'birds', 'output': 'raw'}]}
    reset_config_stores()


def test_the_list_marks_a_raw_output_profile_invalid_and_keeps_the_rest(client: TestClient) -> None:
    created = client.post(f'{BASE}/ingest_profiles', json={'name': 'good', 'body': body('cars')})
    assert created.status_code == 201, created.text
    _store_raw_profile(client, 'old_raw')

    listed = client.get(f'{BASE}/ingest_profiles')

    assert listed.status_code == 200, listed.text
    rows = {p['name']: p for p in listed.json()['profiles']}
    assert rows['good']['valid'] is True
    assert rows['good']['invalid_reason'] is None
    assert rows['old_raw']['valid'] is False
    reason = rows['old_raw']['invalid_reason']
    assert 'output' in reason
    assert 'raw' in reason
    assert rows['old_raw']['models'] == ['birds']


def test_a_raw_output_profile_cannot_be_activated(client: TestClient) -> None:
    _store_raw_profile(client, 'old_raw')

    response = client.post(f'{BASE}/ingest_profiles/old_raw/activate', json={})

    assert response.status_code == 422, response.text
    assert 'output' in response.text
    assert client.get(f'{BASE}/ingest_profiles').json()['active']['name'] is None


def test_opening_a_raw_output_profile_answers_a_served_reason_not_a_500(client: TestClient) -> None:
    _store_raw_profile(client, 'old_raw')

    response = client.get(f'{BASE}/ingest_profiles/old_raw')

    assert response.status_code == 409, response.text
    assert response.json()['detail']['error'] == 'ingest_profile_invalid'
