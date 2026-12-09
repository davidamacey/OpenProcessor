"""On-demand loading (``OP_TRITON_ON_DEMAND=true``): a model Triton did not preload loads on first use."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from src.clients import model_residency as residency


class _AioClient:
    def __init__(self, ready: set[str] | None = None, fail: str | None = None) -> None:
        self.ready = set(ready or ())
        self.fail = fail
        self.loads: list[str] = []

    async def is_model_ready(self, name: str, client_timeout: float | None = None) -> bool:
        return name in self.ready

    async def load_model(self, name: str, client_timeout: float | None = None) -> None:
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

    def is_model_ready(self, name: str, client_timeout: float | None = None) -> bool:
        assert client_timeout, 'every sync control call carries a deadline'
        return name in self.ready

    def load_model(self, name: str, client_timeout: float | None = None) -> None:
        assert client_timeout, 'every sync control call carries a deadline'
        with self.lock:
            self.loads.append(name)
        if self.fail == name:
            raise RuntimeError(f'failed to load {name}')
        self.ready.add(name)


@pytest.fixture(autouse=True)
def _profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_TRITON_ON_DEMAND', raising=False)


def test_the_default_loads_nothing_and_asks_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _SyncClient()
    residency.ensure_loaded_sync(client, 'arcface_w600k_r50')
    assert client.loads == []


def test_a_value_that_is_not_a_boolean_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'ingset')
    with pytest.raises(ValueError, match='OP_TRITON_ON_DEMAND'):
        residency.on_demand()


def test_a_missing_model_is_loaded_and_then_not_asked_for_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    client = _SyncClient()
    residency.ensure_loaded_sync(client, 'scrfd_10g_bnkps')
    residency.ensure_loaded_sync(client, 'scrfd_10g_bnkps')
    assert client.loads == ['scrfd_10g_bnkps']


def test_a_ready_model_is_not_reloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Triton reloads a loaded model on a second load request: never ask for it."""
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    client = _SyncClient(ready={'pe_image_encoder'})
    residency.ensure_loaded_sync(client, 'pe_image_encoder')
    assert client.loads == []


def test_a_failed_load_fails_the_call_and_is_retried_next_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    client = _SyncClient(fail='paddleocr_det_trt_uint8')
    with pytest.raises(RuntimeError, match='paddleocr_det_trt_uint8'):
        residency.ensure_loaded_sync(client, 'paddleocr_det_trt_uint8')
    client.fail = None
    residency.ensure_loaded_sync(client, 'paddleocr_det_trt_uint8')
    assert client.loads == ['paddleocr_det_trt_uint8', 'paddleocr_det_trt_uint8']


def test_a_load_that_raced_another_process_counts_when_the_model_became_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')

    class Racing(_SyncClient):
        def load_model(self, name: str, client_timeout: float | None = None) -> None:
            self.ready.add(name)  # another API worker's load finished first
            raise RuntimeError('model is being loaded')

    residency.ensure_loaded_sync(Racing(), 'mobileclip2_s2_image_encoder')


def test_a_model_unloaded_after_it_was_ready_is_loaded_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    client = _SyncClient(ready={'arcface_w600k_r50'})
    residency.ensure_loaded_sync(client, 'arcface_w600k_r50')
    assert client.loads == []
    client.ready.clear()  # a manual unload or a Triton restart
    residency.ensure_loaded_sync(client, 'arcface_w600k_r50')
    assert client.loads == ['arcface_w600k_r50']


@pytest.mark.asyncio
async def test_the_async_path_loads_again_after_an_unload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    client = _AioClient()
    await residency.ensure_loaded(client, 'paddleocr_det_trt_uint8')
    client.ready.clear()
    await residency.ensure_loaded(client, 'paddleocr_det_trt_uint8')
    assert client.loads == ['paddleocr_det_trt_uint8', 'paddleocr_det_trt_uint8']


@pytest.mark.asyncio
async def test_the_pool_loads_before_it_infers(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.clients.triton_pool_core import AsyncTritonPool

    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    pool = AsyncTritonPool(url='unused:1', pool_size=1, max_concurrent=2)
    aio = _AioClient()
    order: list[str] = []

    class Client(_AioClient):
        async def load_model(self, name: str, client_timeout: float | None = None) -> None:
            order.append('load')
            await super().load_model(name, client_timeout)

        async def infer(self, *_a: Any, **_k: Any) -> str:
            order.append('infer')
            return 'result'

    client = Client()
    pool._clients = [client]
    pool._semaphore = asyncio.Semaphore(2)
    pool._lock = asyncio.Lock()
    pool._stats.requests_per_channel[0] = 0
    pool._initialized = True
    assert await pool.infer('scrfd_10g_bnkps', [], []) == 'result'
    assert order == ['load', 'infer']
    assert aio.loads == []


class _InferringClient(_SyncClient):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def load_model(self, name: str, client_timeout: float | None = None) -> None:
        self.calls.append(f'load {name}')
        super().load_model(name, client_timeout)

    def infer(self, model_name: str, *_a: Any, **_k: Any) -> str:
        assert model_name in self.ready, 'inference reached an unloaded model'
        self.calls.append(f'infer {model_name}')
        return 'result'


def test_the_core_client_loads_a_model_before_it_infers(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.clients.triton_client import TritonClient

    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    tc = object.__new__(TritonClient)
    tc.client = _InferringClient()
    tc.max_retries, tc.retry_base_delay, tc.retry_max_delay = 0, 0.0, 0.0
    assert tc._infer_with_retry('mobileclip2_s2_image_encoder', [], []) == 'result'
    assert tc.client.calls == [
        'load mobileclip2_s2_image_encoder',
        'infer mobileclip2_s2_image_encoder',
    ]


@pytest.fixture
def pe_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(residency.TritonModelConfig, 'CORE_ENCODER', 'pe')


def test_the_inactive_family_is_the_one_the_core_encoder_does_not_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(residency.TritonModelConfig, 'CORE_ENCODER', 'pe')
    assert residency.inactive_encoder_models() == {
        'mobileclip2_s2_image_encoder',
        'mobileclip2_s2_text_encoder',
    }
    monkeypatch.setattr(residency.TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    assert residency.inactive_encoder_models() == {
        'pe_image_encoder',
        'pe_crop_encoder',
        'pe_text_encoder',
    }


@pytest.mark.usefixtures('pe_core')
def test_a_model_of_the_inactive_family_loads_on_demand_without_the_switch() -> None:
    """A default install preloads only the active family; the other loads when a call needs it."""
    client = _SyncClient()
    residency.ensure_loaded_sync(client, 'mobileclip2_s2_image_encoder')
    assert client.loads == ['mobileclip2_s2_image_encoder']


@pytest.mark.usefixtures('pe_core')
def test_a_model_of_the_active_family_is_never_asked_for_without_the_switch() -> None:
    client = _SyncClient()
    residency.ensure_loaded_sync(client, 'pe_image_encoder')
    residency.ensure_loaded_sync(client, 'yolov11_small_trt_end2end')
    assert client.loads == []


@pytest.mark.usefixtures('pe_core')
def test_an_inactive_model_that_was_never_built_fails_the_call_instead_of_hanging() -> None:
    client = _SyncClient(fail='mobileclip2_s2_text_encoder')
    with pytest.raises(RuntimeError, match='failed to load mobileclip2_s2_text_encoder'):
        residency.ensure_loaded_sync(client, 'mobileclip2_s2_text_encoder')


@pytest.mark.asyncio
@pytest.mark.usefixtures('pe_core')
async def test_load_unloaded_loads_only_the_inactive_family_without_the_switch() -> None:
    client = _AioClient(ready={'pe_image_encoder'})
    loaded = await residency.load_unloaded(
        lambda: client,
        ['pe_image_encoder', 'mobileclip2_s2_image_encoder', 'yolov11_small_trt_end2end'],
    )
    assert loaded == ['mobileclip2_s2_image_encoder']
    assert client.loads == ['mobileclip2_s2_image_encoder']


@pytest.mark.asyncio
@pytest.mark.usefixtures('pe_core')
async def test_load_unloaded_does_not_ask_for_a_client_when_nothing_loads_on_demand() -> None:
    def no_client() -> Any:
        raise AssertionError('the client was asked for')

    assert await residency.load_unloaded(no_client, ['pe_image_encoder']) == []
