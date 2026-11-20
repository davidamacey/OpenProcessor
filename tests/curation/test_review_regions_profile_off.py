"""``GET /review/regions`` with the region profile off serves an empty queue that
says why, not rows written under an earlier profile (GH #51)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from curation.crops_route_fakes import record
from curation.review_rail_fakes import QueueCalls, review_client, serve_review_queue
from src.routers.curation import _common


P = f'{_common.config.api_prefix}/projects/default'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return review_client(monkeypatch)


@pytest.fixture
def calls(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> QueueCalls:
    return serve_review_queue(client.app, monkeypatch, records=[record(1)])


@pytest.fixture
def profile_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        'src.services.detection.profile_registry.get_active_region_profile', lambda: None
    )


def test_regions_tab_is_an_explained_empty_queue_when_the_profile_is_off(
    client: TestClient, calls: QueueCalls, profile_off: None
) -> None:
    body = client.get(f'{P}/review/regions').json()
    assert (body['total'], body['items']) == (0, [])
    assert 'region profile is off' in body['empty_reason']
    assert calls.pages == []


def test_locate_says_the_profile_is_off(
    client: TestClient, calls: QueueCalls, profile_off: None
) -> None:
    body = client.get(f'{P}/review/regions/locate', params={'crop_id': 'c1'}).json()
    assert (body['in_queue'], body['reason']) == (False, 'region_profile_off')
    assert calls.locates == []


def test_other_tabs_are_unaffected_by_the_profile_being_off(
    client: TestClient, calls: QueueCalls, profile_off: None
) -> None:
    body = client.get(f'{P}/review/to_label').json()
    assert body['total'] == 1
    assert [tab for tab, _f, _kw in calls.pages] == ['to_label']


@pytest.mark.usefixtures('reference_region_profile')
def test_regions_tab_serves_rows_when_a_profile_is_active(
    client: TestClient, calls: QueueCalls
) -> None:
    body = client.get(f'{P}/review/regions').json()
    assert body['total'] == 1
    assert [tab for tab, _f, _kw in calls.pages] == ['regions']
