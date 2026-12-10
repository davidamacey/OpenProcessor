"""``GET`` and ``PUT /models/{name}/suppression``: the bounds answer 422, a head with no suppression refuses
``iou`` and ``agnostic`` naming the model and the field, and the stored values come back as the effective ones."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from src.domain.suppression import SuppressionSettings
from tests._suppression_fake import NMS, TOPK, install_store, no_session, write_model


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, SuppressionSettings]:
    """The stored settings, in place of the table."""
    rows = install_store(monkeypatch, tmp_path, {'plain_nms': NMS, 'one_to_one': TOPK})
    write_model(tmp_path, 'oriented', NMS, task='obb')
    return rows


@pytest.fixture
def client(store: dict[str, SuppressionSettings]) -> Iterator[TestClient]:
    from src.main import app

    with no_session():
        yield TestClient(app, raise_server_exceptions=False)


def test_a_model_with_no_stored_settings_runs_with_its_own(client: TestClient) -> None:
    body = client.get('/models/plain_nms/suppression').json()
    assert body['has_nms'] is True
    assert body['defaults'] == {'conf': 0.25, 'iou': 0.7, 'agnostic': True, 'max_det': 300}
    assert body['settings'] == {'conf': None, 'iou': None, 'agnostic': None, 'max_det': None}
    assert body['effective'] == body['defaults']
    assert client.get('/v1/models/plain_nms/suppression').json() == body


def test_the_per_model_setting_persists_and_wins_over_the_default(
    client: TestClient, store: dict[str, SuppressionSettings]
) -> None:
    put = client.put('/models/plain_nms/suppression', json={'conf': 0.4, 'agnostic': False})
    assert put.status_code == 200, put.text
    assert store['plain_nms'] == SuppressionSettings(conf=0.4, agnostic=False)
    got = client.get('/models/plain_nms/suppression').json()
    assert got['settings'] == {'conf': 0.4, 'iou': None, 'agnostic': False, 'max_det': None}
    assert got['effective'] == {'conf': 0.4, 'iou': 0.7, 'agnostic': False, 'max_det': 300}
    # A null (or an empty body) is the model's own value again, and stores nothing.
    assert client.put('/models/plain_nms/suppression', json={}).status_code == 200
    assert 'plain_nms' not in store


@pytest.mark.parametrize(
    'body',
    [
        {'conf': 1.5},
        {'conf': -0.1},
        {'iou': 1.01},
        {'iou': -1},
        {'max_det': 0},
        {'max_det': 301},
        {'max_det': 1.5},
        {'nms': 0.5},
    ],
)
def test_out_of_bounds_values_answer_422_and_store_nothing(
    client: TestClient, store: dict[str, SuppressionSettings], body: dict[str, Any]
) -> None:
    assert client.put('/models/plain_nms/suppression', json=body).status_code == 422
    assert store == {}


def test_a_head_without_suppression_takes_conf_and_max_det_and_refuses_iou_and_agnostic(
    client: TestClient, store: dict[str, SuppressionSettings]
) -> None:
    got = client.get('/models/one_to_one/suppression').json()
    assert got['has_nms'] is False
    assert got['defaults'] == {'conf': 0.25, 'iou': None, 'agnostic': None, 'max_det': 300}
    assert (
        client.put('/models/one_to_one/suppression', json={'conf': 0.5, 'max_det': 20}).status_code
        == 200
    )
    assert store['one_to_one'] == SuppressionSettings(conf=0.5, max_det=20)
    for field, value in (('iou', 0.5), ('agnostic', True)):
        resp = client.put('/models/one_to_one/suppression', json={field: value})
        assert resp.status_code == 422, field
        detail = resp.json()['detail']
        assert detail['error'] == 'suppression_not_supported'
        assert (detail['model'], detail['field']) == ('one_to_one', field)
    assert store['one_to_one'] == SuppressionSettings(conf=0.5, max_det=20), (
        'a refusal stores nothing'
    )


def test_a_missing_model_and_a_model_that_is_not_a_box_detector_are_refused(
    client: TestClient,
) -> None:
    assert client.get('/models/absent/suppression').status_code == 404
    refused = client.put('/models/oriented/suppression', json={'conf': 0.3})
    assert refused.status_code == 422
    assert refused.json()['detail']['error'] == 'not_a_box_detector'
