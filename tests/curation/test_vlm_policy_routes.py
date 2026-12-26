"""`GET/PUT /vlm/policy` over an in-memory settings index."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from config_store.memory_settings import current
from fastapi.testclient import TestClient

from curation.ingest_fakes import project_has_no_stored_choice


URL = '/curation/projects/default/vlm/policy'
INGEST_URL = '/curation/projects/default/ingest/policy'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    from _curation_app import shared_curation_app

    from src.routers.curation import router as curation_router

    app = shared_curation_app(curation_router)
    with TestClient(app) as c:
        yield c


def test_get_returns_the_defaults_when_never_written(client: TestClient) -> None:
    assert client.get(URL).json() == {
        'revision': 0,
        'scope': 'off',
        'conf_max': 0.8,
        'per_cluster': 5,
        'max_crops_per_day': 0,
        'sample_frac': 1.0,
        'region_verify': 'vlm',
    }


def test_a_project_that_never_chose_a_scope_has_the_background_worker_off(
    client: TestClient,
) -> None:
    """Switching a VLM on must not start labeling the whole project: until a person picks a scope
    the continuous worker and the auto-label VLM stage select nothing."""
    assert client.get(URL).json()['scope'] == 'off'


def test_put_round_trips_and_bumps_the_revision(client: TestClient) -> None:
    put = {'expected_revision': 0, 'scope': 'representatives', 'per_cluster': 3}
    first = client.put(URL, json=put)
    assert first.status_code == 200, first.text
    assert first.json()['revision'] == 1
    got = client.get(URL).json()
    assert (got['scope'], got['per_cluster'], got['conf_max']) == ('representatives', 3, 0.8)
    assert client.put(URL, json={'expected_revision': 1}).json()['scope'] == 'off'
    assert current().policies['vlm_policy']['revision'] == 2


def test_stale_expected_revision_is_409_and_writes_nothing(client: TestClient) -> None:
    assert client.put(URL, json={'expected_revision': 0, 'scope': 'off'}).status_code == 200
    stored_policies = copy.deepcopy(current().policies)
    stale = client.put(URL, json={'expected_revision': 0, 'scope': 'all'})
    assert stale.status_code == 409
    assert stale.json()['detail']['error'] == 'revision_conflict'
    assert current().policies == stored_policies
    assert client.get(URL).json()['scope'] == 'off'


@pytest.mark.parametrize(
    'bad',
    [
        {'scope': 'sometimes'},
        {'sample_frac': 0.0},
        {'sample_frac': 1.5},
        {'conf_max': 1.2},
        {'per_cluster': 0},
        {'max_crops_per_day': -1},
        {'surprise': 1},
    ],
)
def test_invalid_bodies_are_422(client: TestClient, bad: dict[str, Any]) -> None:
    assert client.put(URL, json={'expected_revision': 0, **bad}).status_code == 422


def test_vlm_and_ingest_policies_do_not_clobber_each_other(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_has_no_stored_choice(monkeypatch)
    assert client.put(URL, json={'expected_revision': 0, 'scope': 'off'}).status_code == 200
    assert client.put(INGEST_URL, json={'expected_revision': 0}).status_code == 200
    assert client.get(URL).json()['scope'] == 'off'
    assert client.put(URL, json={'expected_revision': 1, 'scope': 'uncertain'}).status_code == 200
    assert client.get(INGEST_URL).json()['revision'] == 1


def test_region_verify_round_trips_and_rejects_unknown_values(client: TestClient) -> None:
    put = client.put(URL, json={'expected_revision': 0, 'region_verify': 'none'})
    assert put.status_code == 200, put.text
    assert client.get(URL).json()['region_verify'] == 'none'
    bad = client.put(URL, json={'expected_revision': 1, 'region_verify': 'sometimes'})
    assert bad.status_code == 422
