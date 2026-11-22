"""PUT /settings answers 409 for a stale revision: the defaults write used to be last-write-wins."""

from __future__ import annotations

import pytest
from _config_fixtures import make_project
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fixtures.job_rows import create_default_vector_tables, seed_default_spaces


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'api_async_engine')]

URL = '/curation/projects/default/settings'


@pytest.fixture(scope='module', autouse=True)
def _default_project(pg):
    project = make_project(pg, 'default')
    # validating a default reads the primary item space's vector table
    seed_default_spaces(pg, project)
    create_default_vector_tables(pg, project)
    return project


@pytest.fixture
def client(pg_env, _default_project, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.config.project_context import current_project
    from src.routers.curation import router as curation_router

    # the strategy registry counts the fields' coverage on the record, under the bound project's id
    monkeypatch.setattr(current_project().record, 'id', _default_project, raising=False)
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    return TestClient(app)


# 'recent' and 'crop_id:asc' order by no field, so the coverage check of a default never answers first
def test_two_puts_with_the_same_revision_one_wins_and_one_is_409(client: TestClient) -> None:
    revision = client.get(URL).json()['revision']
    first = client.put(URL, json={'defaults': {'sort': 'recent'}, 'expected_revision': revision})
    second = client.put(
        URL, json={'defaults': {'sort': 'crop_id:asc'}, 'expected_revision': revision}
    )
    assert first.status_code == 200, first.text
    assert second.status_code == 409, second.text
    assert second.json()['detail']['error'] == 'revision_conflict'
    stored = client.get(URL).json()
    assert stored['defaults'] == {'sort': 'recent'}
    assert stored['revision'] == revision + 1


def test_a_put_without_expected_revision_is_refused(client: TestClient) -> None:
    assert client.put(URL, json={'defaults': {'sort': 'recent'}}).status_code == 422


def test_a_single_write_with_the_current_revision_succeeds(client: TestClient) -> None:
    revision = client.get(URL).json()['revision']
    done = client.put(
        URL, json={'defaults': {'sort': 'crop_id:asc'}, 'expected_revision': revision}
    )
    assert done.status_code == 200, done.text
    assert done.json()['revision'] == revision + 1
