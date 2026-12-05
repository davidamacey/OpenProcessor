"""A blur computation that fails fails the image; it is not stored as a flat (blur 0.0) frame."""

from __future__ import annotations

from typing import Any

import pytest
from _content_fake import offline_file

from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.services.curation.ingest_gpu_decode import GpuDecodeFrame


pytestmark = pytest.mark.usefixtures('offline_photos')


@pytest.mark.asyncio
async def test_a_failed_blur_fails_the_image_and_stores_nothing(
    monkeypatch: pytest.MonkeyPatch, record_rows: Any
) -> None:
    def _broken(*_a: object, **_k: object) -> float:
        raise ValueError('laplacian failed')

    monkeypatch.setattr(GpuDecodeFrame, 'full_var', _broken)
    svc, _ = _make_service()
    result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/photo.jpg')
    assert result.status == 'failed'
    assert result.error_kind == 'blur_failed'
    assert 'laplacian failed' in (result.error or '')
    assert not record_rows.photos
    assert not record_rows.items
