"""Every upload-size refusal is a 413 with the served sentence ``File too large. Maximum: <N>MB``.

A GPX file over its own 20 MB cap used to answer 422 ``invalid_request`` from the GPX reader and
a model file over its cap 400; both now raise ``UploadTooLargeError`` with the cap they enforce,
and the app-level handler answers the shape of the per-file cap (``detail``, ``max_file_size_mb``,
``request_id``).
"""

from __future__ import annotations

import io

import pytest
from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient

from src.core.upload_limits import (
    GPX_MAX_BYTES,
    GPX_MAX_MB,
    UploadTooLargeError,
    upload_too_large_handler,
)
from src.routers import models_export
from src.routers.curation import library_tracks
from tests._fake_args import fake_session


def _upload(size: int, name: str) -> UploadFile:
    return UploadFile(io.BytesIO(b'x' * size), filename=name)


def test_the_handler_serves_the_cap_the_refusing_route_names() -> None:
    app = FastAPI()
    app.exception_handler(UploadTooLargeError)(upload_too_large_handler)

    @app.post('/gpx')
    def refuse() -> None:
        raise UploadTooLargeError(cap_mb=GPX_MAX_MB)

    response = TestClient(app, raise_server_exceptions=False).post('/gpx')

    assert response.status_code == 413
    body = response.json()
    assert body['detail'] == 'File too large. Maximum: 20MB'
    assert body['max_file_size_mb'] == 20
    assert 'request_id' in body


@pytest.mark.asyncio
async def test_a_gpx_file_over_its_cap_is_refused_as_too_large_not_invalid() -> None:
    files = [_upload(10, 'ok.gpx'), _upload(GPX_MAX_BYTES + 1, 'big.gpx')]

    with pytest.raises(UploadTooLargeError) as refused:
        await library_tracks.upload_gpx_route(session=fake_session(object()), files=files)

    assert refused.value.cap_mb == GPX_MAX_MB == 20


@pytest.mark.asyncio
async def test_a_model_file_over_its_cap_is_refused_as_too_large_not_a_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(models_export, 'MAX_FILE_SIZE_BYTES', 10)

    with pytest.raises(UploadTooLargeError) as refused:
        await models_export.upload_model(
            file=_upload(11, 'm.pt'),
            purpose='find wheels',
            served_name=None,
            max_batch=32,
            auto_load=True,
        )

    assert refused.value.cap_mb == models_export.MAX_FILE_SIZE_MB
