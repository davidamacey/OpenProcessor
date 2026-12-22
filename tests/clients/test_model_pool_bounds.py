"""Every wait of the Triton pool on the inference path is bounded: the slot wait of ``infer``
(``asyncio.timeout``, https://docs.python.org/3/library/asyncio-task.html#asyncio.timeout) and the
readiness and load calls (tritonclient ``client_timeout``: the longest the call may take)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.clients import model_residency
from src.clients.model_pool import AsyncModelPool
from src.utils.retry import RetryExhaustedError
from tests._engine_fake import HoldsEveryModel


@pytest.fixture(autouse=True)
def _engine_holds_every_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake channels serve no model control: every model they are asked for is resident."""
    monkeypatch.setattr('src.clients.engine_control.EngineControl', HoldsEveryModel)


class _Channel:
    """A ``tritonclient.grpc.aio`` client that records the keyword arguments of its calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.ready = True

    async def infer(self, model: str, inputs: list[Any], **kw: Any) -> str:
        self.calls.append(('infer', kw))
        return 'answer'

    async def is_model_ready(self, model: str, **kw: Any) -> bool:
        self.calls.append(('is_model_ready', kw))
        return self.ready

    async def load_model(self, model: str, **kw: Any) -> None:
        self.calls.append(('load_model', kw))


def _pool(channel: _Channel, *, slots: int = 1) -> AsyncModelPool:
    pool = AsyncModelPool(url='t:8001', pool_size=1, max_concurrent=slots)
    pool._servers = {'t:8001': [channel]}
    pool._indexes = {'t:8001': 0}
    pool._semaphore = asyncio.Semaphore(slots)
    pool._lock = asyncio.Lock()
    pool._stats.requests_per_channel[0] = 0
    pool._initialized = True
    return pool


@pytest.mark.asyncio
async def test_a_call_that_finds_no_free_slot_gives_up_after_its_own_timeout() -> None:
    pool = _pool(_Channel(), slots=1)
    assert pool._semaphore is not None
    await pool._semaphore.acquire()  # the one slot is held by another call
    with pytest.raises(RetryExhaustedError) as caught:
        await asyncio.wait_for(pool.infer('m', [], [], timeout=0.05, retries=0), timeout=5)
    assert 'stage=triton_pool cause=semaphore' in str(caught.value)
    assert pool.get_stats()['active_requests'] == 0  # the failed wait took no slot


@pytest.mark.asyncio
async def test_a_slot_that_frees_inside_the_timeout_is_taken() -> None:
    channel = _Channel()
    pool = _pool(channel, slots=1)
    assert pool._semaphore is not None
    await pool._semaphore.acquire()
    asyncio.get_running_loop().call_later(0.05, pool._semaphore.release)
    assert await asyncio.wait_for(pool.infer('m', [], [], timeout=5, retries=0), timeout=5) == (
        'answer'
    )


@pytest.mark.asyncio
async def test_the_readiness_and_load_calls_carry_a_client_timeout() -> None:
    channel = _Channel()
    pool = _pool(channel)
    await pool.is_model_ready('m')
    await pool.load_model('m')
    assert channel.calls == [
        ('is_model_ready', {'client_timeout': model_residency.READY_TIMEOUT_S}),
        ('load_model', {'client_timeout': model_residency.LOAD_TIMEOUT_S}),
    ]
