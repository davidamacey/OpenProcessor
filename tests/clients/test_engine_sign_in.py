"""Signed calls against a server that refuses unsigned ones, and what a refused sign-in costs.

Every client class of the product is driven at the door of :mod:`clients._engine_door`. A wrong
secret is asked once, costs no attempt of a bulk run, and is logged once with the file's name and
never its content. A secret file that is set and unreadable stops a process at its start.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from clients._engine_door import SECRET, AsyncInterceptor, Door, DoorServer
from clients._engine_server import PE_IMAGE, YOLO, Running
from clients._model_repo import write_model
from clients._video_engine_fake import Script, serving, window_end
from curation.ingest_fakes import _make_service
from fastapi import HTTPException
from starlette.requests import Request
from structlog.testing import capture_logs

from src.clients import frame_engine, model_residency, video_engine
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.clients.engine_control import EngineControl, EngineControlError, SyncEngineControl
from src.clients.model_deadline import infer_with_deadline
from src.clients.model_pool import AsyncModelPool
from src.config import engine_client
from src.config.env import EnvError
from src.core.error_handlers import engine_unavailable_response
from src.core.exceptions import EngineUnavailableError
from src.domain import frame_engine_wire as wire
from src.domain.job_failure import JobFailedError
from src.routers.curation.health import frame_engine_status
from src.services import engine_inference
from src.services.curation import ingest_gpu_decode, reprocess_job
from src.services.curation.bulk_ingest.source_queue import RETRY_PAUSE_S
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE
from src.services.embedding_spaces import reindex
from src.services.models import model_wait
from src.services.models.model_control import ModelControlService
from src.tasks import embedding_reindex, jobs_a
from src.tasks.runtime import gpu_app
from src.utils.retry import RetryExhaustedError, refused_sign_in_in
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from src.domain.content_ref import PhotoFile
    from src.services.engine_inference import Photo
    from src.tasks.runtime.context import JobContext


@pytest.fixture(autouse=True)
def worker_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that has not declared itself the API, with fresh "logged once" memory."""
    monkeypatch.setattr(engine_client._PROCESS, 'queue_class', 'bulk')
    monkeypatch.delenv(engine_client.QUEUE_CLASS_VAR, raising=False)
    monkeypatch.delenv(engine_client.CLIENT_VAR, raising=False)
    engine_client._secret.cache_clear()
    engine_client._report.cache_clear()
    ingest_gpu_decode._READY.clear()


@pytest.fixture
def secret_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / 'engine_client_secret'
    path.write_text(SECRET + '\n', encoding='utf-8')
    monkeypatch.setenv(engine_client.SECRET_FILE_VAR, str(path))
    return path


def _served(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, door: Door, models: dict[str, str]
) -> DoorServer:
    write_model(tmp_path, YOLO, 'yolo26')
    write_model(tmp_path, PE_IMAGE, 'pe')
    server = DoorServer(door, models)
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', server.url)
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'unrelated_model')
    return server


@pytest.fixture
def door(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, secret_file: Path
) -> Iterator[DoorServer]:
    server = _served(monkeypatch, tmp_path, Door(), {YOLO: '', PE_IMAGE: ''})
    yield server
    server.stop()


@pytest.fixture
def wrong_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, secret_file: Path
) -> Iterator[DoorServer]:
    """A door whose secret is not the one this process holds."""
    server = _served(
        monkeypatch, tmp_path, Door(secret='another-secret-of-at-least-32-bytes'), {YOLO: ''}
    )
    yield server
    server.stop()


def _image_inputs() -> tuple[list[Any], list[Any]]:
    import tritonclient.grpc as grpcclient

    tensor = grpcclient.InferInput('images', [1, 3, 640, 640], 'UINT8')
    tensor.set_data_from_numpy(np.zeros((1, 3, 640, 640), np.uint8))
    return [tensor], [grpcclient.InferRequestedOutput('output0')]


def _sync_calls(url: str) -> None:
    import tritonclient.grpc as grpcclient

    client = grpcclient.InferenceServerClient(url=url)
    control = SyncEngineControl(client)
    assert control.can_serve(YOLO)
    model_residency.ensure_loaded_sync(client, YOLO)
    control.read_index()
    asyncio.run(control.statistics(YOLO))
    inputs, outputs = _image_inputs()
    infer_with_deadline(client, YOLO, inputs, outputs)
    asyncio.run(control.unload(YOLO))


@pytest.mark.asyncio
async def test_every_client_class_is_signed_as_a_worker(door: DoorServer) -> None:
    await asyncio.to_thread(_sync_calls, door.url)

    control = EngineControl()
    assert await control.server_ready()
    await control.load(YOLO)
    assert await control.is_ready(YOLO)
    await control.index()
    await control.config(YOLO)
    await control.statistics(YOLO)
    await control.infer(YOLO, {'images': np.zeros((1, 3, 640, 640), np.uint8)}, ['output0'])
    await control.unload(YOLO)

    pool = AsyncModelPool(url=door.url, pool_size=1)
    await pool.initialize()
    try:
        assert await pool.health_check()
        await pool.is_model_ready(YOLO)
        await pool.probe_model_ready(YOLO)
        await pool.get_model_output_names(YOLO)
        inputs, outputs = _image_inputs()
        await pool.infer(YOLO, inputs, outputs)
    finally:
        await pool.close()

    assert door.door.refused == []
    assert {queue_class for _, queue_class in door.door.admitted} == {'bulk'}
    for method in ('ModelInfer', 'RepositoryModelLoad', 'RepositoryModelUnload', 'ModelConfig'):
        assert door.door.classes(method), method


@pytest.mark.asyncio
async def test_an_engine_without_a_door_takes_signed_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, secret_file: Path
) -> None:
    write_model(tmp_path, YOLO, 'yolo26')
    from clients._engine_server import Engine

    old = Running(Engine({YOLO: ''}))
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', old.url)
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    try:
        await EngineControl().load(YOLO)
        assert await EngineControl().is_ready(YOLO)
    finally:
        old.stop()


@pytest.mark.asyncio
async def test_the_video_client_is_signed(socket_dir: Path, secret_file: Path) -> None:
    door = Door()
    script = Script(events=[window_end(0, 0.0, 1.0, done=True)])
    async with serving(script, socket_dir / 'v.sock', [AsyncInterceptor(door)]) as url:
        client = video_engine.VideoEngineClient((url,))
        try:
            assert (await client.statuses())[0].status is not None
            assert await client.load_model(url, YOLO)
            events = [e async for e in client.analyse(url, pb.AnalyseRequest(), event_wait_s=5.0)]
            await client.cancel(url, 'video')
        finally:
            await client.close()
    assert len(events) == 1
    assert door.refused == []
    (service,) = pb.DESCRIPTOR.services_by_name.values()
    assert {name for name, _ in door.admitted} == {call.name for call in service.methods}


@pytest.mark.asyncio
async def test_the_video_engine_refusing_is_final(socket_dir: Path, secret_file: Path) -> None:
    door = Door(secret='another-secret-of-at-least-32-bytes')
    async with serving(Script(), socket_dir / 'v.sock', [AsyncInterceptor(door)]) as url:
        client = video_engine.VideoEngineClient((url,))
        try:
            with pytest.raises(
                video_engine.VideoEngineSignInRefusedError, match='refused this client'
            ):
                await client.load_model(url, YOLO)
        finally:
            await client.close()
    assert door.refused == ['LoadModel']


def _refusal_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if 'engine_credentials_refused:' in r.getMessage()
    ]


@pytest.mark.asyncio
async def test_a_refused_call_is_asked_once_and_logged_once(
    wrong_secret: DoorServer, secret_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    seen = wrong_secret.door.refused
    pool = AsyncModelPool(url=wrong_secret.url, pool_size=1)
    await pool.initialize()
    plan = wire.EnginePlan(branches=('signals',))
    try:
        # a photo call: no retry, no "is the model loaded" question, no second call
        with pytest.raises(frame_engine.EngineCallError) as failed:
            await model_residency.call_reloading(
                (YOLO,),
                lambda: frame_engine.process(pool, b'x', plan),
                errors=(frame_engine.EngineCallError,),
                failed=lambda _outcome: True,
                url=wrong_secret.url,
            )
        assert (failed.value.code, failed.value.attempts) == ('UNAUTHENTICATED', 1)
        assert not failed.value.refused, 'a refused sign-in says nothing of the photo'
        assert seen == ['ModelInfer']

        seen.clear()
        readiness = await frame_engine.probe_ready(pool)
        assert (readiness.ready, readiness.attempts) == (False, 1)
        assert seen == ['ModelReady']

        seen.clear()
        with pytest.raises(EngineControlError):
            await model_residency.ensure_loaded(YOLO, url=wrong_secret.url)
        assert seen == ['ModelReady']
    finally:
        await pool.close()

    lines = _refusal_lines(caplog)
    assert len(lines) == 1
    assert str(secret_file) in lines[0]
    assert SECRET not in caplog.text


def test_a_refused_sync_call_is_asked_once(wrong_secret: DoorServer) -> None:
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException

    client = grpcclient.InferenceServerClient(url=wrong_secret.url)
    inputs, outputs = _image_inputs()
    with pytest.raises(RetryExhaustedError) as caught:
        model_residency.call_reloading_sync(
            client,
            YOLO,
            lambda: infer_with_deadline(client, YOLO, inputs, outputs),
            errors=(InferenceServerException,),
        )
    assert wrong_secret.door.refused == ['ModelInfer']
    assert refused_sign_in_in(caught.value)


@pytest.mark.asyncio
async def test_a_load_refused_for_the_caller_is_not_checked_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, secret_file: Path
) -> None:
    """A client that is no operator may ask but not load: one load call, no index read after it."""
    server = _served(monkeypatch, tmp_path, Door(), {YOLO: ''})
    server.engine.load_error[YOLO] = (grpc_code('PERMISSION_DENIED'), 'OPERATOR_ONLY')
    try:
        with pytest.raises(EngineControlError, match='OPERATOR_ONLY'):
            await model_residency.ensure_loaded(YOLO)
        assert [call for call, _ in server.engine.calls] == ['ready', 'load']
    finally:
        server.stop()


def grpc_code(name: str) -> Any:
    import grpc

    return grpc.StatusCode[name]


@pytest.mark.asyncio
async def test_a_wrong_secret_costs_no_ingest_attempt(wrong_secret: DoorServer) -> None:
    """The batch is refused before a photo is read (503 ``engine_unavailable`` with ``Retry-After``),
    and a photo already past that check fails with the kind a bulk run retries without counting."""
    service, _ = _make_service()
    pool = AsyncModelPool(url=wrong_secret.url, pool_size=1)
    await pool.initialize()
    service.frame_engine = pool
    service.model_pool = pool
    try:
        with pytest.raises(EngineUnavailableError) as refused:
            await ingest_gpu_decode.require_ready_engine(service)
        assert refused.value.load_failure is None

        failure = await ingest_gpu_decode.call_engine(
            pool, b'x', wire.EnginePlan(branches=('signals',)), caller='ingest'
        )
    finally:
        await pool.close()
    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    kind = ingest_gpu_decode.engine_failure_kind(failure)
    assert kind == ERROR_KIND_ENGINE_UNAVAILABLE
    assert kind in RETRY_PAUSE_S, 'a transient kind: the file waits and uses no attempt'
    assert wrong_secret.door.refused == ['ModelReady', 'ModelInfer']


@pytest.mark.asyncio
async def test_the_health_and_model_routes_name_the_refusal(wrong_secret: DoorServer) -> None:
    import tritonclient.grpc.aio as grpcclient_aio

    client = grpcclient_aio.InferenceServerClient(url=wrong_secret.url)
    try:
        with pytest.raises(HTTPException) as health:
            await frame_engine_status(client)
    finally:
        await client.close()
    assert health.value.status_code == 503
    assert cast('dict[str, str]', health.value.detail)['error'] == 'engine_credentials_refused'

    with pytest.raises(UpstreamError) as index:
        await ModelControlService().get_repository_index()
    assert index.value.reason == 'engine_credentials_refused'

    control = ModelControlService()
    loaded, _why = await control.load_model(YOLO, for_person=True)
    assert not loaded
    with pytest.raises(RetryExhaustedError):
        control.raise_sign_in_refusal()


def test_the_secret_is_read_again_when_its_file_changes(secret_file: Path) -> None:
    assert engine_client.engine_headers()['authorization'] == f'Bearer {SECRET}'
    secret_file.write_text('a-second-secret-of-at-least-32-bytes\n', encoding='utf-8')
    assert engine_client.engine_headers() == {
        'authorization': 'Bearer a-second-secret-of-at-least-32-bytes',
        'op-client': 'openprocessor',
        'op-queue-class': 'bulk',
    }


def test_no_secret_file_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(engine_client.SECRET_FILE_VAR, raising=False)
    engine_client.require_engine_secret()
    assert engine_client.engine_headers() == {}


def test_the_class_of_a_call(monkeypatch: pytest.MonkeyPatch, secret_file: Path) -> None:
    def chosen() -> str:
        return engine_client.engine_headers()['op-queue-class']

    assert chosen() == 'bulk'
    engine_client.declare_api_process()
    assert chosen() == 'interactive'
    with engine_client.queue_class_scope('backfill'):
        assert chosen() == 'backfill'
    monkeypatch.setenv(engine_client.QUEUE_CLASS_VAR, 'live')
    assert chosen() == 'live'
    with engine_client.queue_class_scope('bulk'):
        assert chosen() == 'bulk'


@pytest.mark.parametrize(
    'content', [None, b'', b'two\nlines-of-a-secret', b'\xff\xfe not text'], ids=repr
)
def test_a_secret_that_cannot_be_used_stops_the_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    content: bytes | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = tmp_path / 'engine_client_secret'
    if content is not None:
        path.write_bytes(content)
    monkeypatch.setenv(engine_client.SECRET_FILE_VAR, str(path))
    with pytest.raises(EnvError, match=engine_client.SECRET_FILE_VAR):
        engine_client.require_engine_secret()
    with pytest.raises(SystemExit, match=engine_client.SECRET_FILE_VAR):
        gpu_app._on_worker_init()
    assert 'lines-of-a-secret' not in caplog.text


def test_an_unknown_class_word_stops_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(engine_client.QUEUE_CLASS_VAR, 'urgent')
    with pytest.raises(EnvError, match=engine_client.QUEUE_CLASS_VAR):
        engine_client.require_engine_secret()


def _sent_class() -> str:
    return engine_client.engine_headers()['op-queue-class']


@pytest.mark.asyncio
async def test_an_ingest_call_is_bulk_in_the_api(
    monkeypatch: pytest.MonkeyPatch, secret_file: Path
) -> None:
    sent: list[str] = []

    async def call(*_args: Any, **_kwargs: Any) -> Any:
        sent.append(_sent_class())
        failure = ingest_gpu_decode.EngineFailure(ingest_gpu_decode.CALL_FAILED, 'not asked')
        return SimpleNamespace(outcome=failure)

    monkeypatch.setattr(ingest_gpu_decode, 'call_engine_decoded', call)
    monkeypatch.setattr(ingest_gpu_decode, 'ingest_derived_spec', lambda *_a, **_k: None)
    engine_client.declare_api_process()
    service, _ = _make_service()
    await ingest_gpu_decode.run_engine_stage(service, cast('PhotoFile', object()), 'a' * 32)
    assert sent == ['bulk']
    assert _sent_class() == 'interactive'


@pytest.mark.asyncio
async def test_a_call_a_person_waits_on_is_interactive_in_a_worker(
    monkeypatch: pytest.MonkeyPatch, secret_file: Path
) -> None:
    sent: list[str] = []

    async def run(*_args: Any, **_kwargs: Any) -> None:
        sent.append(_sent_class())

    async def none_off() -> frozenset[str]:
        return frozenset()

    monkeypatch.setattr(engine_inference, 'run', run)
    monkeypatch.setattr(engine_inference.residency, 'turned_off', none_off)
    plan = wire.EnginePlan(branches=('signals',))
    await engine_inference.run_for_person(cast('Photo', object()), plan)
    assert sent == ['interactive']
    assert _sent_class() == 'bulk'


class _Context:
    project_id = 1
    job_id = 'job'

    async def client(self, _name: str) -> Any:
        async def service() -> None:
            return None

        return SimpleNamespace(service=service)


@pytest.mark.asyncio
async def test_a_job_that_runs_stored_photos_again_is_a_backfill(
    monkeypatch: pytest.MonkeyPatch, secret_file: Path
) -> None:
    sent: list[str] = []

    async def rerun(*_args: Any) -> tuple[dict[str, Any], bool]:
        sent.append(_sent_class())
        return {}, False

    @contextlib.asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[None]:
        yield

    async def no_pass(_ctx: Any) -> None:
        return None

    monkeypatch.setattr(jobs_a.support, 'bound_project', bound)
    monkeypatch.setattr(jobs_a, '_start_plate_pass', no_pass)
    monkeypatch.setattr(reprocess_job, 'run_reprocess', rerun)
    monkeypatch.setattr(reindex, 'run_reindex', rerun)
    context = cast('JobContext', _Context())
    await jobs_a.reprocess(context)
    await embedding_reindex.embedding_reindex(context)
    assert sent == ['backfill', 'backfill']
    assert _sent_class() == 'bulk'


# --- background work: jobs and workers ---------------------------------------------------------

#: Kept at import: ``tests/conftest.py`` answers "every model is READY" in its place for every test.
_READ_MODELS_STATE = model_wait.read_models_state


@pytest.fixture
def real_models_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_wait, 'read_models_state', _READ_MODELS_STATE)


class _Reporter:
    def cancelled(self) -> bool:
        return False

    async def progress(self, *_args: Any, **_kwargs: Any) -> None:
        return None


class _Clock:
    """Time that only passes while the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


async def _waiting_job(work: Any, **kw: Any) -> tuple[JobFailedError, _Clock]:
    clock = _Clock()
    with pytest.raises(JobFailedError) as failed:
        await model_wait.retry_while_models_load(
            work, _Reporter(), sleep=clock.sleep, clock=clock, **kw
        )
    return failed.value, clock


@pytest.mark.asyncio
async def test_a_job_waiting_for_models_stops_at_once_on_a_wrong_secret(
    wrong_secret: DoorServer,
    real_models_state: None,
) -> None:
    async def work() -> None:
        raise EngineUnavailableError('the image engine is not ready; retry later')

    failed, clock = await _waiting_job(work)
    assert (failed.code, str(failed)) == (
        'engine_credentials_refused',
        engine_client.REFUSED_MESSAGE,
    )
    assert clock.slept == []
    assert wrong_secret.door.refused == ['RepositoryIndex']


@pytest.mark.asyncio
async def test_a_job_whose_load_is_refused_fails_with_the_same_code(
    wrong_secret: DoorServer,
) -> None:
    failed, clock = await _waiting_job(lambda: model_residency.ensure_loaded(YOLO))
    assert failed.code == 'engine_credentials_refused'
    assert clock.slept == []
    assert wrong_secret.door.refused == ['ModelReady']


@pytest.mark.asyncio
async def test_a_job_refused_on_one_call_only_is_not_reported_as_an_engine_fault() -> None:
    """A client that may list the models and may not run one: every model reads READY."""

    async def work() -> None:
        try:
            raise frame_engine.EngineCallError(
                'refused', overloaded=False, code='PERMISSION_DENIED'
            )
        except frame_engine.EngineCallError as exc:
            raise EngineUnavailableError('the image engine did not answer') from exc

    async def ready() -> model_wait.ModelsState:
        return model_wait.ModelsState(1)

    failed, _ = await _waiting_job(work, read_state=ready)
    assert failed.code == 'engine_credentials_refused'


@pytest.mark.asyncio
async def test_a_stream_worker_waits_out_a_wrong_secret_and_goes_on_when_it_is_fixed(
    monkeypatch: pytest.MonkeyPatch,
    wrong_secret: DoorServer,
    secret_file: Path,
    real_models_state: None,
) -> None:
    monkeypatch.setattr(model_wait, 'required_model_names', lambda: [YOLO])
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        assert len(slept) < 5, 'the fixed secret was not picked up'
        if len(slept) == 2:
            secret_file.write_text(wrong_secret.door.secret + '\n', encoding='utf-8')

    with capture_logs() as logs:
        state = await model_wait.wait_while_models_load(lambda: False, sleep=sleep)
    assert state.all_ready
    assert len(slept) == 2
    [paused] = [e for e in logs if e['event'] == 'models_loading_pausing']
    assert paused['summary'] == f'engine_credentials_refused: {engine_client.REFUSED_MESSAGE}'


@pytest.mark.asyncio
async def test_an_ingest_request_on_a_wrong_secret_is_not_told_to_retry(
    wrong_secret: DoorServer,
    real_models_state: None,
) -> None:
    request = Request(
        {
            'type': 'http',
            'method': 'POST',
            'path': '/x',
            'headers': [],
            'query_string': b'',
            'app': SimpleNamespace(routes=[], state=SimpleNamespace()),
        }
    )
    exc = EngineUnavailableError('the image engine took none of the new photos of this request')
    response = await engine_unavailable_response(request, exc)
    body = json.loads(bytes(response.body))
    assert response.status_code == 503
    assert body['detail']['error'] == 'engine_credentials_refused'
    assert 'retry-after' not in response.headers
