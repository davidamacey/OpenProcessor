"""On-demand loading: a model of the repository that the engine did not preload loads on first use."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tritonclient.utils import InferenceServerException

from src.clients import engine_control, model_residency as residency
from src.utils.retry import RetryExhaustedError


class _Engine:
    """The engine's repository calls, installed in place of ``EngineControl``."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        ready: set[str] | None = None,
        fail: str | None = None,
    ) -> None:
        self.ready = set(ready or ())
        self.fail = fail
        self.loads: list[str] = []
        monkeypatch.setattr(engine_control, 'EngineControl', lambda *_a, **_k: self)

    async def is_ready(self, name: str) -> bool:
        return name in self.ready

    async def load(self, name: str) -> None:
        await asyncio.sleep(0.01)
        self.loads.append(name)
        if self.fail == name:
            raise RuntimeError(f'failed to load {name}')
        self.ready.add(name)


class _SyncClient:
    def __init__(self, ready: set[str] | None = None, fail: str | None = None) -> None:
        self.ready = set(ready or ())
        self.fail = fail
        self.loads: list[str] = []
        self.lock = threading.Lock()

    def is_model_ready(
        self, name: str, client_timeout: float | None = None, headers: Any = None
    ) -> bool:
        assert client_timeout, 'every sync control call carries a deadline'
        return name in self.ready

    def load_model(
        self, name: str, client_timeout: float | None = None, headers: Any = None
    ) -> None:
        assert client_timeout, 'every sync control call carries a deadline'
        with self.lock:
            self.loads.append(name)
        if self.fail == name:
            raise RuntimeError(f'failed to load {name}')
        self.ready.add(name)

    def get_model_repository_index(
        self, *, as_json: bool, client_timeout: float, headers: Any = None
    ) -> Any:
        assert client_timeout, 'every sync control call carries a deadline'
        return {'models': [{'name': name, 'state': 'READY'} for name in self.ready]}

    # the calls only a make-room policy uses (tests/clients/test_model_residency_make_room.py)

    def get_inference_statistics(
        self, model_name: str, *, as_json: bool, client_timeout: float, headers: Any = None
    ) -> Any:
        raise AssertionError('no make_room was given')

    def unload_model(self, model_name: str, *, client_timeout: float, headers: Any = None) -> None:
        raise AssertionError('no make_room was given')


@pytest.mark.parametrize(
    'name',
    [
        'yolo26_small_trt',
        'arcface_w600k_r50_uint8',
        'mobileclip2_s2_text_encoder',
        'yolo26_small_pose',
        'my_uploaded_detector',
    ],
)
def test_every_repository_model_loads_on_first_use(name: str) -> None:
    client = _SyncClient()
    residency.ensure_loaded_sync(client, name)
    assert client.loads == [name]


def test_the_engines_own_model_is_never_asked_for() -> None:
    client = _SyncClient()
    residency.ensure_loaded_sync(client, 'frame_engine')
    assert client.loads == []


def test_a_missing_model_is_loaded_and_then_not_asked_for_again() -> None:
    client = _SyncClient()
    residency.ensure_loaded_sync(client, 'scrfd_10g_bnkps')
    residency.ensure_loaded_sync(client, 'scrfd_10g_bnkps')
    assert client.loads == ['scrfd_10g_bnkps']


def test_a_ready_model_is_not_reloaded() -> None:
    """The frame engine reloads a loaded model on a second load request: never ask for it."""
    client = _SyncClient(ready={'pe_image_encoder'})
    residency.ensure_loaded_sync(client, 'pe_image_encoder')
    assert client.loads == []


def test_a_failed_load_fails_the_call_and_is_retried_next_time() -> None:
    client = _SyncClient(fail='paddleocr_det_trt_uint8')
    with pytest.raises(RuntimeError, match='paddleocr_det_trt_uint8'):
        residency.ensure_loaded_sync(client, 'paddleocr_det_trt_uint8')
    client.fail = None
    residency.ensure_loaded_sync(client, 'paddleocr_det_trt_uint8')
    assert client.loads == ['paddleocr_det_trt_uint8', 'paddleocr_det_trt_uint8']


def test_a_load_that_raced_another_process_counts_when_the_model_became_ready() -> (
    None
):  # smoke: a load that raced another process counts when the model became ready

    class Racing(_SyncClient):
        def load_model(
            self, name: str, client_timeout: float | None = None, headers: Any = None
        ) -> None:
            self.ready.add(name)  # another API worker's load finished first
            raise RuntimeError('model is being loaded')

    residency.ensure_loaded_sync(Racing(), 'mobileclip2_s2_image_encoder')


def test_a_model_unloaded_after_it_was_ready_is_loaded_again() -> None:
    client = _SyncClient(ready={'arcface_w600k_r50'})
    residency.ensure_loaded_sync(client, 'arcface_w600k_r50')
    assert client.loads == []
    client.ready.clear()  # a manual unload or a frame engine restart
    residency.ensure_loaded_sync(client, 'arcface_w600k_r50')
    assert client.loads == ['arcface_w600k_r50']


@pytest.mark.asyncio
async def test_the_async_path_loads_again_after_an_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Engine(monkeypatch)
    await residency.ensure_loaded('paddleocr_det_trt_uint8')
    client.ready.clear()
    await residency.ensure_loaded('paddleocr_det_trt_uint8')
    assert client.loads == ['paddleocr_det_trt_uint8', 'paddleocr_det_trt_uint8']


@pytest.mark.asyncio
async def test_a_pool_call_that_finds_the_model_unloaded_loads_it_and_runs_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.clients.model_pool import AsyncModelPool

    pool = AsyncModelPool(url='unused:1', pool_size=1, max_concurrent=2)
    engine = _Engine(monkeypatch)
    order: list[str] = []

    class Client:
        async def infer(self, *_a: Any, **_k: Any) -> str:
            order.append('infer')
            if 'scrfd_10g_bnkps' not in engine.ready:
                raise InferenceServerException(msg='not loaded', status='StatusCode.NOT_FOUND')
            return 'result'

    original = engine.load

    async def load(name: str) -> None:
        order.append('load')
        await original(name)

    monkeypatch.setattr(engine, 'load', load)
    client = Client()
    pool._clients = [client]
    pool._semaphore = asyncio.Semaphore(2)
    pool._lock = asyncio.Lock()
    pool._stats.requests_per_channel[0] = 0
    pool._initialized = True
    assert await pool.infer('scrfd_10g_bnkps', [], []) == 'result'
    assert order == ['infer', 'load', 'infer']
    assert engine.loads == ['scrfd_10g_bnkps']


@pytest.mark.asyncio
async def test_a_pool_metadata_read_of_an_unloaded_model_loads_it_and_runs_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.clients.model_pool import AsyncModelPool

    pool = AsyncModelPool(url='unused:1', pool_size=1, max_concurrent=2)
    engine = _Engine(monkeypatch)

    class Client:
        async def get_model_metadata(self, *_a: Any, **_k: Any) -> dict[str, Any]:
            if 'scrfd_10g_bnkps' not in engine.ready:
                raise InferenceServerException(msg='not loaded', status='StatusCode.NOT_FOUND')
            return {'outputs': [{'name': 'score', 'shape': ['-1', '1']}]}

    pool._clients = [Client()]
    pool._lock = asyncio.Lock()
    pool._initialized = True
    assert await pool.get_model_output_shape('scrfd_10g_bnkps', 'score') == (-1, 1)
    assert await pool.get_model_output_names('scrfd_10g_bnkps') == ['score']
    assert engine.loads == ['scrfd_10g_bnkps']


class _InferringClient(_SyncClient):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def load_model(
        self, name: str, client_timeout: float | None = None, headers: Any = None
    ) -> None:
        self.calls.append(f'load {name}')
        super().load_model(name, client_timeout)

    def infer(self, model_name: str, *_a: Any, **_k: Any) -> str:
        self.calls.append(f'infer {model_name}')
        if model_name not in self.ready:
            raise InferenceServerException(msg='not loaded', status='StatusCode.NOT_FOUND')
        return 'result'


def test_the_core_client_loads_a_model_its_call_found_unloaded() -> None:
    from src.clients.model_client import ModelClient

    tc = object.__new__(ModelClient)
    tc.client = _InferringClient()
    tc.max_retries, tc.retry_base_delay, tc.retry_max_delay = 0, 0.0, 0.0
    tc.make_room = None
    assert tc._infer_with_retry('mobileclip2_s2_image_encoder', [], []) == 'result'
    assert tc.client.calls == [
        'infer mobileclip2_s2_image_encoder',
        'load mobileclip2_s2_image_encoder',
        'infer mobileclip2_s2_image_encoder',
    ]


def _refusal(name: str) -> InferenceServerException:
    return InferenceServerException(
        msg=f"model '{name}' is not ready", status='StatusCode.UNAVAILABLE'
    )


@pytest.mark.parametrize(
    ('failures', 'runs'),
    [
        ([_refusal('pe_text_encoder')], 2),
        ([_refusal('pe_text_encoder')] * 2, 2),
        ([InferenceServerException(msg='socket closed', status='StatusCode.UNAVAILABLE')], 1),
    ],
    ids=['refused, then ready', 'refused twice', 'another failure of a ready model'],
)
def test_a_sync_call_refused_as_not_ready_runs_once_more_when_the_model_is_ready_by_then(
    failures: list[Exception], runs: int
) -> None:
    client = _SyncClient(ready={'pe_text_encoder'})
    left, ran = list(failures), []

    def call() -> str:
        ran.append(1)
        if left:
            raise left.pop(0)
        return 'result'

    def reload() -> str:
        return residency.call_reloading_sync(
            client, 'pe_text_encoder', call, errors=(InferenceServerException,)
        )

    if len(failures) < runs:
        assert reload() == 'result'
    else:
        with pytest.raises(RetryExhaustedError) as caught:
            reload()
        assert caught.value.last_error is failures[-1]
    assert len(ran) == runs
    assert client.loads == []


@pytest.mark.asyncio
async def test_a_pool_call_refused_as_not_ready_runs_once_more_when_the_model_is_ready_by_then(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _Engine(monkeypatch, ready={'scrfd_10g_bnkps'})
    ran: list[int] = []

    async def call() -> str:
        ran.append(1)
        if len(ran) == 1:
            raise _refusal('scrfd_10g_bnkps')
        return 'result'

    result = await residency.call_reloading(
        ('scrfd_10g_bnkps',),
        call,
        errors=(InferenceServerException,),
        failed=lambda outcome: isinstance(outcome, Exception),
    )
    assert result == 'result'
    assert len(ran) == 2
    assert engine.loads == []


def test_a_model_that_was_never_built_fails_the_call_instead_of_hanging() -> None:
    client = _SyncClient(fail='mobileclip2_s2_text_encoder')
    with pytest.raises(RuntimeError, match='failed to load mobileclip2_s2_text_encoder'):
        residency.ensure_loaded_sync(client, 'mobileclip2_s2_text_encoder')


@pytest.mark.asyncio
async def test_load_unloaded_loads_only_what_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _Engine(monkeypatch, ready={'pe_image_encoder'})
    loaded = await residency.load_unloaded(
        ['pe_image_encoder', 'mobileclip2_s2_image_encoder', 'frame_engine', 'yolo26_small_trt'],
    )
    assert loaded == ['mobileclip2_s2_image_encoder', 'yolo26_small_trt']
    assert engine.loads == loaded


@pytest.mark.asyncio
async def test_a_pool_call_that_answers_asks_the_engine_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.clients.model_pool import AsyncModelPool

    pool = AsyncModelPool(url='unused:1', pool_size=1, max_concurrent=2)
    engine = _Engine(monkeypatch)
    asked: list[str] = []

    async def is_ready(name: str) -> bool:
        asked.append(name)
        return True

    monkeypatch.setattr(engine, 'is_ready', is_ready)

    class Client:
        async def infer(self, *_a: Any, **_k: Any) -> str:
            return 'result'

        async def get_model_metadata(self, *_a: Any, **_k: Any) -> dict[str, Any]:
            return {'outputs': [{'name': 'score', 'shape': ['-1', '1']}]}

    pool._clients = [Client()]
    pool._semaphore = asyncio.Semaphore(2)
    pool._lock = asyncio.Lock()
    pool._stats.requests_per_channel[0] = 0
    pool._initialized = True
    for _ in range(3):
        assert await pool.infer('scrfd_10g_bnkps', [], []) == 'result'
    assert await pool.get_model_output_names('scrfd_10g_bnkps') == ['score']
    assert asked == []
    assert engine.loads == []


class _CountingClient(_SyncClient):
    def __init__(self) -> None:
        super().__init__(ready={'mobileclip2_s2_image_encoder', 'pe_text_encoder'})
        self.asked = 0

    def is_model_ready(
        self, name: str, client_timeout: float | None = None, headers: Any = None
    ) -> bool:
        self.asked += 1
        return super().is_model_ready(name, client_timeout)

    def infer(self, *_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(as_numpy=lambda _name: np.ones((1, 4), dtype=np.float32))


def test_a_sync_client_call_that_answers_asks_the_engine_nothing() -> None:
    from src.clients.model_client import ModelClient

    tc = object.__new__(ModelClient)
    tc.client = _CountingClient()
    tc.max_retries, tc.retry_base_delay, tc.retry_max_delay = 0, 0.0, 0.0
    tc.make_room = None
    tc._infer_with_retry('mobileclip2_s2_image_encoder', [], [])
    assert tc.client.asked == 0


def test_a_text_encode_that_answers_asks_the_engine_nothing() -> None:
    from src.clients.pe_text_backends import FrameEngineTextBackend

    client = _CountingClient()
    FrameEngineTextBackend(lambda: client).encode(np.zeros((1, 3), dtype=np.int64))
    assert client.asked == 0
