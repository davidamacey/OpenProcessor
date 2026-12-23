"""``POST /ingest/image`` waits for the frame engine at most :data:`SYNC_DEADLINE_SECONDS`, and a
spent budget answers a 503 that names the stage; a worker's photo keeps its long budget.

2026-11-26: an engine that answered the slab overload 22 times kept one request waiting 123 s while
its client had given up at 60 s. The fake engine here waits 4 s per try (the engine's own slab
wait) on a clock the test moves, so the budgets run in microseconds.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import grpc
import pytest
from fake_clock import ManualClock
from fastapi import FastAPI, Request
from tritonclient.utils import InferenceServerException

from curation.engine_fakes import Engine
from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.clients import frame_engine
from src.core.error_handlers import engine_unavailable_response
from src.core.exceptions import EngineUnavailableError
from src.domain.content_ref import PhotoFile
from src.routers.curation import ingest as route
from src.services.curation.ingest_batch import run_ingest_batch
from src.services.curation.ingest_finish import PhotoJob
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE


if TYPE_CHECKING:
    from _content_fake import PhotoFront


class _SlabEngine(Engine):
    def __init__(self, clock: ManualClock) -> None:
        super().__init__('ok', {})
        self.clock = clock
        self.tries = 0

    async def infer(self, model: str, inputs: list, outputs: list, **kw: Any) -> Any:
        self.tries += 1
        self.clock.advance(min(4.0, kw['timeout']))
        raise InferenceServerException(
            msg='overload: slab: 2732544 bytes of the region not free in time',
            status=str(grpc.StatusCode.RESOURCE_EXHAUSTED),
        )


@pytest.fixture
def world(photo_front: PhotoFront, monkeypatch: pytest.MonkeyPatch) -> Any:
    clock = ManualClock(1000.0)
    clock.install(monkeypatch)
    svc, model_server = _make_service()
    engine = _SlabEngine(clock)
    svc.frame_engine = engine
    loose = cast('Any', model_server)

    async def ready(_model: str) -> bool:
        return True

    loose.is_model_ready = ready

    async def service(_registry: Any, *, stages: Any = None) -> Any:
        return svc

    monkeypatch.setattr(route, 'get_ingest_service', service)
    return SimpleNamespace(
        front=photo_front, svc=svc, engine=engine, clock=clock, registry=SimpleNamespace()
    )


@pytest.mark.asyncio
async def test_a_single_image_the_engine_keeps_refusing_is_a_503_naming_the_stage_in_budget(
    world: Any,
) -> None:
    path = world.front.put('one.jpg', _jpeg_bytes(seed=2))
    started = world.clock.now
    with pytest.raises(EngineUnavailableError) as caught:
        await route.curation_ingest_image(route.IngestImageRequest(path=path), world.registry)
    assert world.clock.now - started <= frame_engine.SYNC_DEADLINE_SECONDS
    assert world.engine.tries > 1
    named = caught.value.stage_timeout
    assert named is not None
    assert named.startswith(f'stage=engine cause=slab attempts={world.engine.tries} waited_s=')

    request = Request(
        {'type': 'http', 'method': 'POST', 'path': '/ingest/image', 'headers': [], 'app': FastAPI()}
    )
    response = await engine_unavailable_response(request, caught.value)
    assert response.status_code == 503
    assert response.headers['Retry-After'] == '5'
    assert 'stage=engine cause=slab' in bytes(response.body).decode()


@pytest.mark.asyncio
async def test_a_workers_photo_keeps_the_long_budget(world: Any) -> None:
    path = world.front.put('two.jpg', _jpeg_bytes(seed=3))
    [file] = await route._fingerprints([path])
    assert isinstance(file, PhotoFile)
    started = world.clock.now
    [result] = await world.svc.ingest_photos([PhotoJob(file, path)])
    waited = world.clock.now - started
    assert result.error_kind == ERROR_KIND_ENGINE_UNAVAILABLE
    assert result.stage_timeout is not None
    assert frame_engine.SYNC_DEADLINE_SECONDS < waited <= frame_engine.DEADLINE_SECONDS


@pytest.mark.asyncio
async def test_a_batch_the_engine_did_not_answer_in_time_says_so(world: Any) -> None:
    path = world.front.put('three.jpg', _jpeg_bytes(seed=4))
    [file] = await route._fingerprints([path])
    assert isinstance(file, PhotoFile)
    with pytest.raises(EngineUnavailableError) as caught:
        await run_ingest_batch(world.svc, [file], [path], 'test')
    assert caught.value.stage_timeout is not None
    assert caught.value.stage_timeout.startswith('stage=engine cause=slab')
