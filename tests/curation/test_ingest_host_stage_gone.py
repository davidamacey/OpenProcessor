"""Python has no host stage: the setting that offered "ingest without the engine" is retired, an
engine that cannot take an ingest answers 503 ``engine_unavailable`` without decoding a photo in
Python, and the bulk preview no longer carries the CPU-path field."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from _content_fake import offline_files
from fastapi import FastAPI, Request
from PIL import Image

from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.config.retired_env import RETIRED_ENV, reject_retired_env
from src.core.error_handlers import engine_unavailable_response
from src.core.exceptions import EngineUnavailableError
from src.routers.curation._ingest_bulk_preview_models import (
    BulkPreview,
    BulkPreviewConfig,
    PreviewRateWire,
)
from src.services.curation.bulk_ingest import preflight_rates


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('name', ['OP_INGEST_GPU_DECODE', 'OP_INGEST_INFLIGHT_MB'])
def test_the_retired_host_stage_settings_are_refused_at_start(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    assert RETIRED_ENV[name].startswith('removed:')
    monkeypatch.setenv(name, '0')
    with pytest.raises(RuntimeError, match=name):
        reject_retired_env()


@pytest.mark.usefixtures('offline_photos')
@pytest.mark.asyncio
async def test_an_ingest_without_a_usable_engine_is_engine_unavailable_and_decodes_nothing(
    monkeypatch: pytest.MonkeyPatch, record_rows: Any
) -> None:
    svc, _triton = _make_service()
    svc.frame_engine = None

    def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('a photo was decoded in Python')

    monkeypatch.setattr(Image, 'open', never)
    with pytest.raises(EngineUnavailableError, match='not configured'):
        await svc.ingest_batch(offline_files([_jpeg_bytes((64, 48), seed=1)]), ['/x/a.jpg'])
    assert not record_rows.photos


def test_engine_unavailable_answers_503_with_retry_after_and_its_code() -> None:
    request = Request(
        {
            'type': 'http',
            'method': 'POST',
            'path': '/curation/ingest',
            'headers': [],
            'app': FastAPI(),
        }
    )
    response = asyncio.run(engine_unavailable_response(request, EngineUnavailableError('down')))
    assert response.status_code == 503
    assert int(response.headers['retry-after']) > 0
    assert json.loads(bytes(response.body))['code'] == 'engine_unavailable'


def test_the_bulk_preview_answers_without_gpu_decode_and_without_a_cpu_large_rate() -> None:
    assert 'gpu_decode' not in BulkPreview.model_fields
    assert 'gpu_decode' not in BulkPreviewConfig.model_fields
    assert PreviewRateWire.model_fields['route'].annotation.__args__ == ('cpu_small', 'gpu_large')  # type: ignore[union-attr]
    assert {r.route for r in preflight_rates.RATES} == {'cpu_small', 'gpu_large'}
    assert 'gpu_decode' not in inspect.signature(preflight_rates.estimate).parameters
    contract = (REPO_ROOT / 'contracts' / 'openapi' / 'curation.json').read_text()
    assert 'gpu_decode' not in contract
