"""The models status route reads each model from the server that holds it (``server_status.py``):
a native model's state and counters from the engine, every other model's from Triton."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from clients._engine_server import CLIP_TEXT, PE_IMAGE, YOLO, Running

from src.clients import model_server
from src.services.models import server_status


TRITON_METRICS = (
    'nv_inference_count{model="pe_image_encoder",version="1"} 40\n'
    'nv_inference_exec_count{model="pe_image_encoder",version="1"} 10\n'
    'nv_inference_compute_infer_duration_us{model="pe_image_encoder",version="1"} 80000\n'
    'nv_inference_count{model="yolo26_small_trt",version="1"} 999\n'
)


def _triton(monkeypatch: pytest.MonkeyPatch, *, up: bool = True) -> list[str]:
    seen: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if not up:
            raise httpx.ConnectError('refused', request=request)
        if request.url.path == '/v2/repository/index':
            return httpx.Response(200, json=[{'name': PE_IMAGE, 'version': '1', 'state': 'READY'}])
        return httpx.Response(200, text=TRITON_METRICS)

    real = httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        server_status.httpx, 'AsyncClient', lambda **kw: real(transport=transport, **kw)
    )
    return seen


@pytest.mark.asyncio
async def test_a_native_model_reads_its_state_and_counters_from_the_engine(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _triton(monkeypatch)
    engine.engine.states[YOLO] = 'READY'

    probes = await server_status.probe_servers('http://triton:8000', 'http://triton:8002/metrics')

    native = probes.for_model(YOLO)
    assert native.reachable
    assert native.states[YOLO]['state'] == 'READY'
    # the engine's counters, not Triton's 999 for the same name
    assert native.metrics[YOLO]['inference_count'] == 7
    assert native.metrics[YOLO]['exec_count'] == 3
    assert native.metrics[YOLO]['compute_infer_us'] == 2500.0  # 2.5 ms of compute
    assert native.endpoint == engine.url

    other = probes.for_model(PE_IMAGE)
    assert other.states[PE_IMAGE]['state'] == 'READY'
    assert other.metrics[PE_IMAGE]['inference_count'] == 40


@pytest.mark.asyncio
async def test_an_engine_that_cannot_answer_makes_only_its_models_unavailable(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _triton(monkeypatch)
    engine.stop()

    probes = await server_status.probe_servers('http://triton:8000', 'http://triton:8002/metrics')

    assert not probes.for_model(CLIP_TEXT).reachable
    assert probes.for_model(PE_IMAGE).reachable


@pytest.mark.asyncio
async def test_with_no_native_family_the_engine_is_not_asked(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    _triton(monkeypatch)
    monkeypatch.delenv(model_server.NATIVE_FAMILIES_ENV)

    probes = await server_status.probe_servers('http://triton:8000', 'http://triton:8002/metrics')

    assert probes.engine is None
    assert probes.for_model(YOLO) is probes.triton
    assert engine.engine.calls == []


def test_the_engine_statistics_are_read_under_triton_metric_names() -> None:
    stats: dict[str, Any] = {
        'model_stats': [
            {
                'name': 'm',
                'inference_count': '12',
                'execution_count': '4',
                'inference_stats': {
                    'compute_infer': {'count': '4', 'ns': '3000000'},
                    'fail': {'count': '2'},
                },
            },
            {'name': 'unused'},
        ]
    }
    assert server_status.engine_metrics(stats)['m'] == {
        'inference_count': 12.0,
        'exec_count': 4.0,
        'compute_infer_us': 3000.0,
        'inference_failed': 2.0,
    }
    assert server_status.engine_metrics(stats)['unused']['inference_count'] == 0.0
