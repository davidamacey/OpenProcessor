"""AsyncModelPool sends each call to the server its router picks; one server is as before."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tritonclient.utils import InferenceServerException

from src.clients.model_pool import AsyncModelPool
from src.clients.model_router import ModelRouter, NoServerError
from src.utils.retry import RetryExhaustedError


class _Client:
    def __init__(self) -> None:
        self.calls = 0
        self.fails = False
        self.gate = asyncio.Event()

    async def infer(self, *_a: Any, **_k: Any) -> str:
        self.calls += 1
        await self.gate.wait()
        if self.fails:
            raise InferenceServerException(msg='not loaded', status='StatusCode.NOT_FOUND')
        return 'ok'

    async def close(self) -> None:
        pass


def _pool(router: ModelRouter | None, urls: tuple[str, ...]) -> tuple[AsyncModelPool, dict]:
    pool = AsyncModelPool(url=urls[0], pool_size=1, max_concurrent=64, router=router)
    clients = {u: _Client() for u in urls}
    pool._servers = {u: [c] for u, c in clients.items()}
    pool._indexes = dict.fromkeys(urls, 0)
    pool._semaphore = asyncio.Semaphore(64)
    pool._lock = asyncio.Lock()
    for u in urls:
        pool._stats.requests_per_channel[pool._channel_key(u, 0)] = 0
    pool._initialized = True
    return pool, clients


@pytest.fixture(autouse=True)
def _no_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    async def loaded(*_a: Any, **_k: Any) -> bool:
        return True  # the engine holds every model

    monkeypatch.setattr('src.clients.engine_control.EngineControl.is_ready', loaded)


async def _run(pool: AsyncModelPool, clients: dict, n: int) -> None:
    tasks = [asyncio.create_task(pool.infer('yolo', [], [])) for _ in range(n)]
    await asyncio.sleep(0.05)
    for client in clients.values():
        client.gate.set()
    await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_a_second_ready_server_receives_calls() -> None:
    router = ModelRouter({'a': 'a:8001', 'b': 'b:8001'})
    router.update_ready({'a': ['yolo'], 'b': ['yolo']})
    pool, clients = _pool(router, ('a:8001', 'b:8001'))
    await _run(pool, clients, 20)
    assert (clients['a:8001'].calls, clients['b:8001'].calls) == (10, 10)


@pytest.mark.asyncio
async def test_a_server_that_does_not_report_the_model_gets_nothing() -> None:
    router = ModelRouter({'a': 'a:8001', 'b': 'b:8001'})
    router.update_ready({'a': ['yolo'], 'b': ['other']})
    pool, clients = _pool(router, ('a:8001', 'b:8001'))
    await _run(pool, clients, 6)
    assert (clients['a:8001'].calls, clients['b:8001'].calls) == (6, 0)


@pytest.mark.asyncio
async def test_no_ready_server_refuses_the_call() -> None:
    router = ModelRouter({'a': 'a:8001'})
    router.update_ready({})
    pool, _ = _pool(router, ('a:8001',))
    with pytest.raises(NoServerError):
        await pool.infer('yolo', [], [])


@pytest.mark.asyncio
async def test_without_a_router_every_call_goes_to_the_one_configured_server() -> None:
    pool, clients = _pool(None, ('only:8001',))
    await _run(pool, clients, 7)
    assert clients['only:8001'].calls == 7
    assert pool._clients is pool._servers['only:8001']


@pytest.mark.asyncio
async def test_a_call_in_flight_on_a_server_dropped_by_a_new_router_fails_closed() -> None:
    router = ModelRouter({'a': 'a:8001', 'b': 'b:8001'})
    router.update_ready({'a': ['yolo'], 'b': ['yolo']})
    pool, clients = _pool(router, ('a:8001', 'b:8001'))
    first = asyncio.create_task(pool.infer('yolo', [], []))
    await asyncio.sleep(0.01)
    kept = ModelRouter({'b': 'b:8001'})
    kept.update_ready({'b': ['yolo']})
    await pool.adopt_router(kept)
    assert set(pool._servers) == {'b:8001'}
    clients['a:8001'].gate.set()
    clients['b:8001'].gate.set()
    assert (
        await first == 'ok'
    )  # it already holds its channel; nothing new goes to the dropped server
    await pool.infer('yolo', [], [])
    assert clients['a:8001'].calls == 1


@pytest.mark.asyncio
async def test_a_failed_call_to_the_default_engine_loads_even_when_a_stale_report_says_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    async def is_ready(_self: object, name: str) -> bool:
        asked.append(name)
        return True

    monkeypatch.setattr('src.clients.engine_control.EngineControl.is_ready', is_ready)
    router = ModelRouter({'a': 'a:8001', 'b': 'b:8001'})
    router.update_ready(
        {'a': ['yolo']}
    )  # read before an idle unload took the model off the default engine
    pool, clients = _pool(router, ('a:8001', 'b:8001'))
    await _run(pool, clients, 1)
    assert asked == []  # a call that answers asks nothing

    clients['a:8001'].fails = True
    with pytest.raises((InferenceServerException, RetryExhaustedError)):
        await _run(pool, clients, 1)
    assert asked == ['yolo']  # the report is not believed: the engine is asked

    clients['b:8001'].fails = True
    router.update_ready(
        {'b': ['yolo']}
    )  # another server of the profile loads nothing on the default one
    with pytest.raises((InferenceServerException, RetryExhaustedError)):
        await _run(pool, clients, 1)
    assert asked == ['yolo']
    assert clients['b:8001'].calls == 1
