"""``GET`` and ``PATCH {project}/settings/features`` through the real router with the service seam replaced: the
answer carries the features, the revision, the served words and options; a null, an out-of-range value and a stale
revision are refused the way the contract says."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.schemas.curation.project_features import ProjectFeatures
from src.services.curation import project_features
from src.services.rejections import rejection


URL = '/curation/projects/default/settings/features'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.core.db_session import get_db
    from src.routers.curation import project_features as router_module, router as curation_router

    @asynccontextmanager
    async def project_tx(_session: Any, _project: Any):
        yield

    monkeypatch.setattr(router_module, 'project_tx', project_tx)
    monkeypatch.setattr(router_module, 'current_project_id', lambda: 'project-id')

    from _curation_app import shared_curation_app

    app = shared_curation_app(curation_router)

    async def no_database():
        yield None

    app.dependency_overrides[get_db] = no_database
    return TestClient(app)


def _serve(monkeypatch: pytest.MonkeyPatch, features: ProjectFeatures, revision: int = 4) -> None:
    async def read_loaded(_session: Any, _project: Any) -> project_features.Loaded:
        return project_features.Loaded(features, revision, stored=True)

    monkeypatch.setattr(project_features, 'read_loaded', read_loaded)


def test_get_serves_the_features_the_revision_the_words_and_the_options(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, ProjectFeatures(scores='shadow', generic_terms=['vehicle']))
    body = client.get(URL).json()
    assert (body['scores'], body['generic_terms'], body['revision'], body['stored']) == (
        'shadow',
        ['vehicle'],
        4,
        True,
    )
    assert {w['field'] for w in body['settings']} == set(ProjectFeatures.model_fields)
    assert [o['value'] for o in body['options']['scores']] == ['off', 'shadow', 'on']
    assert body['options']['probe_actionable_min_confidence'] == {
        'minimum': 0.0,
        'maximum': 1.0,
        'default': 0.5,
    }


@pytest.mark.parametrize(
    'body',
    [
        {'expected_revision': 1, 'scores': None},
        {'expected_revision': 1, 'probe_actionable_min_confidence': 2},
        {'expected_revision': 1, 'scores': 'sometimes'},
        {'expected_revision': 1, 'nonsense': True},
        {'scores': 'on'},
    ],
)
def test_a_bad_patch_is_422(client: TestClient, body: dict[str, Any]) -> None:
    assert client.patch(URL, json=body).status_code == 422


def test_a_stale_patch_is_409_with_the_current_revision(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def save(_session: Any, _project: Any, _body: Any) -> None:
        raise rejection(409, 'revision_conflict', 'stale', current_revision=7)

    monkeypatch.setattr(project_features, 'save', save)
    answer = client.patch(URL, json={'expected_revision': 3, 'scores': 'on'})
    assert answer.status_code == 409
    assert answer.json()['detail']['error'] == 'revision_conflict'
    assert answer.json()['detail']['current_revision'] == 7


def test_a_patch_answers_with_the_saved_features(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def save(_session: Any, _project: Any, body: Any) -> project_features.Loaded:
        seen.update(body.changes())
        return project_features.Loaded(ProjectFeatures(select_diverse=True), 5, stored=True)

    monkeypatch.setattr(project_features, 'save', save)
    answer = client.patch(URL, json={'expected_revision': 4, 'select_diverse': True})
    assert answer.status_code == 200
    assert (answer.json()['select_diverse'], answer.json()['revision']) == (True, 5)
    assert seen == {'select_diverse': True}


def test_an_unreadable_stored_document_is_a_500_naming_fields_only(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def read_loaded(_session: Any, _project: Any) -> Any:
        raise project_features.UnreadableProjectFeaturesError(['scores'], 9)

    monkeypatch.setattr(project_features, 'read_loaded', read_loaded)
    answer = client.get(URL)
    assert answer.status_code == 500
    assert answer.json()['detail']['error'] == 'project_features_unreadable'
    assert answer.json()['detail']['current_revision'] == 9
