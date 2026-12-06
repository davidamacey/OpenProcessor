"""``GET {api_prefix}/system/capabilities`` and the ``feature_off`` refusal of the export routes."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.routers import models_export
from src.routers.curation import system_capabilities as route
from src.schemas.curation.system_capabilities import CapabilityFeature, SystemCapabilities
from src.services.models.model_export import ExportWorkerUnavailableError


def _document() -> SystemCapabilities:
    return SystemCapabilities(
        footprint='tiny',
        tiers=['core', 'cropwright'],
        gpu=None,
        features=[
            CapabilityFeature(
                name='video_analysis',
                label='Video analysis',
                available=False,
                reason='footprint_off',
                words='Off.',
            ),
            CapabilityFeature(
                name='faces', label='Faces', available=True, reason=None, words='On.'
            ),
        ],
    )


def test_the_route_serves_the_document(monkeypatch: pytest.MonkeyPatch) -> None:
    async def document() -> SystemCapabilities:
        return _document()

    monkeypatch.setattr(route, 'system_capabilities', document)
    app = FastAPI()
    app.include_router(route.global_router, prefix='/curation')
    response = TestClient(app).get('/curation/system/capabilities')
    assert response.status_code == 200
    body = response.json()
    assert (body['footprint'], body['tiers'], body['gpu']) == ('tiny', ['core', 'cropwright'], None)
    assert body['features'][0] == {
        'name': 'video_analysis',
        'label': 'Video analysis',
        'available': False,
        'reason': 'footprint_off',
        'words': 'Off.',
    }
    assert body['features'][1]['reason'] is None


def _export_app(monkeypatch: pytest.MonkeyPatch, footprint: str) -> TestClient:
    async def no_worker() -> None:
        raise ExportWorkerUnavailableError('no consumer')

    monkeypatch.setenv('OP_FOOTPRINT', footprint)
    monkeypatch.setattr(models_export, 'require_export_consumer', no_worker)
    app = FastAPI()
    app.add_exception_handler(RequestRejectedError, request_rejected_response)  # type: ignore[arg-type]
    app.include_router(models_export.router, prefix='/models')
    return TestClient(app)


@pytest.mark.parametrize('footprint', ['tiny', 'small'])
def test_an_export_on_a_home_footprint_without_a_worker_is_a_409_feature_off(
    monkeypatch: pytest.MonkeyPatch, footprint: str
) -> None:
    response = _export_app(monkeypatch, footprint).post('/models/my_model/export', json={})
    assert response.status_code == 409
    detail = response.json()['detail']
    assert (detail['error'], detail['reason']) == ('feature_off', 'footprint_off')
    assert '--profile export' in detail['message']


def test_an_export_on_the_standard_footprint_without_a_worker_stays_a_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _export_app(monkeypatch, 'standard').post('/models/my_model/export', json={})
    assert response.status_code == 503
