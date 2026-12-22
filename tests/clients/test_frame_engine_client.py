"""The API's frame-engine client (``src/clients/frame_engine.py``): one unary call per image
through the pool, the pool's bounded retry on the overload status, and what is left after it."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any, cast

import grpc
import numpy as np
import pytest
from fake_clock import ManualClock
from tritonclient.utils import InferenceServerException

from src.clients import frame_engine, model_pool
from src.clients.model_pool import AsyncModelPool
from src.config import frame_engine as frame_engine_config
from src.domain import frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile


#: The engine's settings reader on an empty environment, recorded (engine/crates/frame_engine/tests/golden/).
SETTINGS_CASES = (
    Path(__file__).resolve().parents[2]
    / 'engine/crates/frame_engine/tests/golden/settings_cases.json'
)
PLAN = wire.EnginePlan(
    branches=('detect', 'embed_frame'),
    detector=wire.DetectorSpec('det', 640, 114),
    embed=wire.EmbedSpec('pe', 336),
    crops='inline',
)


class _Result:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self.outputs = outputs

    def as_numpy(self, name: str) -> np.ndarray | None:
        return self.outputs.get(name)


def _text(value: str) -> np.ndarray:
    return np.array([value.encode()], dtype=np.object_)


def _ok_result(branch: str = 'ok') -> _Result:
    status = {'detect': {'status': branch}, 'embed_frame': {'status': 'ok'}}
    if branch == 'error':
        status['detect']['reason'] = 'model_error'
    return _Result(
        {
            'status': _text('ok'),
            'decode_route': _text('gpu'),
            'branch_status': _text(json.dumps(status)),
            'size': np.array([40, 30], np.int32),
            'det_boxes': np.zeros((1, 4), np.float32),
            'det_scores': np.ones(1, np.float32),
            'det_classes': np.zeros(1, np.int32),
            'letterbox': np.array([1.0, 0.0, 0.0]),
            'blur_sums': np.zeros((2, 3), np.int64),
            'box_exposure': np.zeros((2, 3), np.int64),
            'det_source': np.zeros(1, np.int32),
            'det_letterbox': np.array([[1.0, 0.0, 0.0]]),
            'detector_errors': np.array([b'[]'], dtype=np.object_),
            'whole_embedding': np.ones(4, np.float32),
            'crop_jpegs': np.array([b'\xff\xd8x'], dtype=np.object_),
        }
    )


def _status_error(code: grpc.StatusCode) -> InferenceServerException:
    return InferenceServerException(msg=f'{code.name}: engine', status=str(code))


class _Client:
    """A channel that answers the scripted errors in order, then the result."""

    def __init__(self, errors: list[Exception], result: Any = None) -> None:
        self.errors = list(errors)
        self.result = result
        self.calls: list[tuple[str, list[Any]]] = []

    async def infer(self, model: str, inputs: list[Any], **_k: Any) -> Any:
        self.calls.append((model, inputs))
        if self.errors:
            raise self.errors.pop(0)
        return self.result


def _pool(client: _Client) -> AsyncModelPool:
    pool = AsyncModelPool(url='frame-engine:8001', pool_size=1, max_concurrent=8)
    pool._servers = {'frame-engine:8001': [client]}
    pool._indexes = {'frame-engine:8001': 0}
    pool._semaphore = asyncio.Semaphore(8)
    pool._lock = asyncio.Lock()
    pool._stats.requests_per_channel[0] = 0
    pool._initialized = True
    return pool


@pytest.fixture(autouse=True)
def _no_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    async def loaded(*_a: Any, **_k: Any) -> bool:
        return True  # the engine holds every model

    async def no_wait(_s: float) -> None:
        return None

    monkeypatch.setattr(frame_engine, 'RETRY_SLEEP', no_wait)
    monkeypatch.setattr('src.clients.engine_control.EngineControl.is_ready', loaded)
    monkeypatch.setattr(model_pool.asyncio, 'sleep', no_wait)


@pytest.mark.asyncio
async def test_one_unary_call_per_image_with_the_image_and_the_plan() -> None:
    client = _Client([], _ok_result())
    answer = await frame_engine.process(_pool(client), b'jpeg-bytes', PLAN)
    [(model, inputs)] = client.calls
    assert model == wire.MODEL_NAME
    assert [i.name() for i in inputs] == ['image', 'plan']
    assert [i.datatype() for i in inputs] == ['BYTES', 'BYTES']
    assert answer.ok
    assert answer.decode_route == 'gpu'
    assert answer.outputs['crop_jpegs'] == [b'\xff\xd8x']
    assert set(answer.outputs) == {'size', *wire.expected_outputs(PLAN)}


SOURCE_CASES = json.loads(
    (Path(__file__).parents[2] / 'contracts/json/frame_engine_source_cases.json').read_text()
)['cases']


def _one_text(inp: Any) -> str:
    """The one element of a BYTES input (KServe: a 4-byte length, then the bytes)."""
    raw = inp._raw_content
    (n,) = struct.unpack_from('<I', raw)
    return bytes(raw[4 : 4 + n]).decode()


@pytest.mark.parametrize('case', [c for c in SOURCE_CASES if 'built' in c], ids=lambda c: c['id'])
@pytest.mark.asyncio
async def test_a_photo_file_is_sent_as_the_pinned_source_document(case: dict[str, Any]) -> None:
    client = _Client([], _ok_result())
    photo = PhotoFile(case['key'], ContentRef(case['size'], case['imohash'], 'f' * 64))
    answer = await frame_engine.process(_pool(client), photo, PLAN)
    [(_, inputs)] = client.calls
    assert [i.name() for i in inputs] == ['source', 'plan']
    assert [i.datatype() for i in inputs] == ['BYTES', 'BYTES']
    assert _one_text(inputs[0]) == case['built']
    assert answer.ok


def test_a_kept_original_is_sent_under_its_rust_key() -> None:
    sha = 'ab' + '0' * 62
    photo = PhotoFile(f'store/projects/12/originals/ab/{sha}', ContentRef(5, '1' * 32, sha))
    assert json.loads(frame_engine.source_document(photo))['key'] == (
        f'projects/12/originals/ab/{sha}'
    )


@pytest.mark.asyncio
async def test_stored_boxes_travel_as_fp64() -> None:
    client = _Client([], _ok_result())
    rows = np.array([[0.1, 0.2, 0.3, 0.4]])
    await frame_engine.process(_pool(client), b'j', PLAN, rows)
    boxes = client.calls[0][1][2]
    assert (boxes.name(), boxes.datatype(), boxes.shape()) == ('boxes', 'FP64', [1, 4])


@pytest.mark.asyncio
async def test_an_overload_is_retried_and_the_next_answer_used() -> None:
    busy = _status_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
    client = _Client([busy, busy], _ok_result())
    answer = await frame_engine.process(_pool(client), b'j', PLAN)
    assert answer.ok
    assert len(client.calls) == 3


@pytest.mark.asyncio
async def test_an_overload_is_retried_until_the_photos_deadline_not_a_fixed_count() -> None:
    busy = _status_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
    many = 3 * (1 + frame_engine.RETRIES)
    client = _Client([busy] * many, _ok_result())
    assert (await frame_engine.process(_pool(client), b'j', PLAN)).ok
    assert len(client.calls) == many + 1


@pytest.mark.asyncio
async def test_an_overload_that_outlasts_the_deadline_is_reported_as_overloaded(
    monkeypatch: pytest.MonkeyPatch, clock: ManualClock
) -> None:
    monkeypatch.setattr(frame_engine, 'DEADLINE_SECONDS', 20.0)  # the waits between tries use it up
    busy = _status_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
    client = _Client([busy] * 100_000)
    with pytest.raises(frame_engine.EngineCallError) as caught:
        await frame_engine.process(_pool(client), b'j', PLAN)
    assert caught.value.overloaded is True
    assert len(client.calls) > 1 + frame_engine.RETRIES


@pytest.mark.parametrize(
    'error',
    [
        InferenceServerException(
            msg=f'{wire.ENGINE_ERROR_PREFIX}kernel failed', status=str(grpc.StatusCode.INTERNAL)
        ),  # the engine's own INTERNAL: the photo's failure
        _status_error(grpc.StatusCode.INVALID_ARGUMENT),
        OSError('connection refused'),
    ],
)
@pytest.mark.asyncio
async def test_any_other_failure_is_not_an_overload(error: Exception) -> None:
    client = _Client([error] * 10)
    with pytest.raises(frame_engine.EngineCallError) as caught:
        await frame_engine.process(_pool(client), b'j', PLAN)
    assert caught.value.overloaded is False
    assert len(client.calls) == 1  # not retryable


@pytest.mark.asyncio
async def test_an_engine_that_stays_unavailable_is_retried_then_not_an_overload() -> None:
    down = _status_error(grpc.StatusCode.UNAVAILABLE)
    client = _Client([down] * 10)
    with pytest.raises(frame_engine.EngineCallError) as caught:
        await frame_engine.process(_pool(client), b'j', PLAN)
    assert caught.value.overloaded is False
    assert len(client.calls) == 1 + frame_engine.RETRIES


@pytest.mark.asyncio
async def test_a_failed_branch_is_an_answer_that_is_not_ok() -> None:
    client = _Client([], _ok_result(branch='error'))
    answer = await frame_engine.process(_pool(client), b'j', PLAN)
    assert answer.status == 'ok'
    assert answer.branches['detect'] == ('error', 'model_error')
    assert not answer.ok


@pytest.mark.asyncio
async def test_a_declined_image_carries_its_reason_and_no_outputs() -> None:
    client = _Client(
        [],
        _Result(
            {
                'status': _text('progressive'),
                'decode_route': _text('none'),
                'branch_status': _text(
                    json.dumps(
                        {b: {'status': 'error', 'reason': 'image_failed'} for b in PLAN.branches}
                    )
                ),
            }
        ),
    )
    answer = await frame_engine.process(_pool(client), b'j', PLAN)
    assert (answer.status, answer.decode_route, answer.outputs) == ('progressive', 'none', {})
    assert not answer.ok


def test_the_address_defaults_to_the_compose_service(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_FRAME_ENGINE_URL', raising=False)
    assert frame_engine_config.frame_engine_url() == 'frame-engine:8001'
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', 'fe-gpu2:8001')
    assert frame_engine_config.frame_engine_url() == 'fe-gpu2:8001'


def test_the_engine_answers_every_request_before_this_client_gives_up() -> None:
    engine = json.loads(SETTINGS_CASES.read_text())['cases'][0]
    assert engine['id'] == 'defaults'
    defaults = engine['ok']
    assert defaults['call_timeout_seconds'] < defaults['request_deadline_seconds']
    assert defaults['request_deadline_seconds'] < frame_engine.TIMEOUT_SECONDS


# --- the caller's budget ---------------------------------------------------------------------


class _SlabClient:
    """An engine that waits ``wait`` seconds (or until the try's deadline) and answers the slab
    overload, every time: the 2026-11-26 hang (the engine's own slab wait is 4 s)."""

    def __init__(self, clock: ManualClock, wait: float = 4.0) -> None:
        self.clock = clock
        self.wait = wait
        self.tries: list[tuple[float, float]] = []  # (clock at the call, its deadline)

    async def infer(self, model: str, inputs: list[Any], **kw: Any) -> Any:
        deadline = kw['client_timeout']
        self.tries.append((self.clock.now, deadline))
        self.clock.advance(min(self.wait, deadline))
        raise InferenceServerException(
            msg='overload: slab: 2732544 bytes of the region not free in time',
            status=str(grpc.StatusCode.RESOURCE_EXHAUSTED),
        )


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> ManualClock:
    fake = ManualClock(1000.0)
    fake.install(monkeypatch)
    return fake


@pytest.mark.asyncio
async def test_a_request_budget_ends_an_overloaded_call_within_the_budget(
    clock: ManualClock,
) -> None:
    client = _SlabClient(clock)
    started = clock.now
    with pytest.raises(frame_engine.EngineCallError) as caught:
        await frame_engine.process(
            _pool(cast('Any', client)), b'j', PLAN, deadline_s=frame_engine.SYNC_DEADLINE_SECONDS
        )
    assert clock.now - started <= frame_engine.SYNC_DEADLINE_SECONDS
    error = caught.value
    assert (error.overloaded, error.budget_spent, error.cause) == (True, True, 'slab')
    assert error.attempts == len(client.tries) > 1
    assert error.stage_timeout is not None
    assert error.stage_timeout.startswith(f'stage=engine cause=slab attempts={error.attempts} ')
    assert 'waited_s=' in error.stage_timeout


@pytest.mark.asyncio
async def test_no_try_is_given_more_time_than_the_budget_has_left(clock: ManualClock) -> None:
    client = _SlabClient(clock, wait=100.0)  # a try that would use all it is given
    started = clock.now
    with pytest.raises(frame_engine.EngineCallError):
        await frame_engine.process(_pool(cast('Any', client)), b'j', PLAN, deadline_s=30.0)
    for at, deadline in client.tries:
        assert at - started + deadline <= 30.0 + frame_engine.MIN_TRY_SECONDS
    assert clock.now - started <= 30.0 + frame_engine.MIN_TRY_SECONDS


@pytest.mark.asyncio
async def test_a_worker_keeps_waiting_past_the_request_budget(clock: ManualClock) -> None:
    client = _SlabClient(clock)
    started = clock.now
    with pytest.raises(frame_engine.EngineCallError) as caught:
        await frame_engine.process(_pool(cast('Any', client)), b'j', PLAN)
    waited = clock.now - started
    assert frame_engine.SYNC_DEADLINE_SECONDS < waited <= frame_engine.DEADLINE_SECONDS
    assert caught.value.budget_spent


@pytest.mark.asyncio
async def test_an_overload_that_clears_inside_the_budget_is_answered(clock: ManualClock) -> None:
    class Clears(_SlabClient):
        async def infer(self, model: str, inputs: list[Any], **kw: Any) -> Any:
            if len(self.tries) == 3:
                return _ok_result()
            return await super().infer(model, inputs, **kw)

    answer = await frame_engine.process(
        _pool(cast('Any', Clears(clock))), b'j', PLAN, deadline_s=30.0
    )
    assert answer.ok


@pytest.mark.parametrize(
    ('message', 'cause'),
    [
        ('overload: slab: 5 bytes of the region not free in time', 'slab'),
        ('overload: budget: 9 bytes of device memory', 'budget'),
        ('overload: 3 requests in flight (cap 3)', 'in_flight'),
        ('something else', 'overload'),
    ],
)
def test_the_engines_word_for_an_overload_names_the_cause(message: str, cause: str) -> None:
    error = frame_engine.engine_call_error(
        InferenceServerException(msg=message, status=str(grpc.StatusCode.RESOURCE_EXHAUSTED)),
        attempts=2,
        waited_s=1.0,
    )
    assert error.cause == cause


def test_a_failure_that_is_not_the_budget_names_no_stage() -> None:
    error = frame_engine.engine_call_error(
        InferenceServerException(msg='x', status=str(grpc.StatusCode.UNAVAILABLE)), attempts=4
    )
    assert (error.budget_spent, error.stage_timeout) == (False, None)
