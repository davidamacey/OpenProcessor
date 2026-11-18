"""The per-process CPU pool and the in-flight gate that keep ingest off the event loop (#241)."""

from __future__ import annotations

import asyncio
import contextvars
import itertools
import threading
import time

import numpy as np
import pytest

from src.utils.cpu_pool import cpu_executor, offload_always, run_cpu


def test_run_cpu_runs_off_the_loop_thread() -> None:
    async def main() -> tuple[int, int]:
        return threading.get_ident(), await run_cpu(threading.get_ident)

    loop_thread, call_thread = asyncio.run(main())
    assert call_thread != loop_thread
    assert cpu_executor()._thread_name_prefix == 'op-cpu-'


def test_run_cpu_carries_the_callers_contextvars() -> None:
    bound = contextvars.ContextVar('bound', default='unset')

    async def main() -> str:
        bound.set('project-a')
        return await run_cpu(bound.get)

    assert asyncio.run(main()) == 'project-a'


def test_run_cpu_passes_keyword_arguments() -> None:
    async def main() -> np.ndarray:
        return await run_cpu(np.stack, [np.zeros(2), np.ones(2)], axis=1)

    assert asyncio.run(main()).shape == (2, 2)


def test_a_slow_cpu_call_does_not_stop_the_event_loop() -> None:
    async def main() -> float:
        ticks: list[float] = []

        async def heartbeat() -> None:
            for _ in range(10):
                ticks.append(time.perf_counter())
                await asyncio.sleep(0.01)

        beat = asyncio.create_task(heartbeat())
        await run_cpu(time.sleep, 0.2)
        await beat
        return max(b - a for a, b in itertools.pairwise(ticks))

    # Run inline (the old behaviour) the loop would stall for the whole 0.2 s.
    assert asyncio.run(main()) < 0.1


def test_embed_crops_preprocessing_does_not_block_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.clients import pe_encoder
    from src.utils import cpu_pool

    monkeypatch.setattr(cpu_pool, 'OFFLOAD_MIN_BYTES', 0)  # the crops here are tiny

    def slow_preprocess(crops: list[np.ndarray]) -> np.ndarray:
        time.sleep(0.2)
        return np.zeros((len(crops), 3, 336, 336), dtype=np.uint8)

    monkeypatch.setattr(pe_encoder, '_preprocess_crops', slow_preprocess)

    class _Result:
        def as_numpy(self, _name: str) -> np.ndarray:
            return np.ones((1, 1024), dtype=np.float32)

    class _Pool:
        async def infer(self, _model, _inputs, **_kw):
            return _Result()

    encoder = pe_encoder.PEEncoder(triton_pool=_Pool())  # type: ignore[arg-type]

    async def main() -> float:
        gaps: list[float] = []

        async def heartbeat() -> None:
            last = time.perf_counter()
            for _ in range(15):
                await asyncio.sleep(0.01)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        beat = asyncio.create_task(heartbeat())
        await encoder.embed_crops([np.zeros((40, 30, 3), dtype=np.uint8)])
        await beat
        return max(gaps)

    assert asyncio.run(main()) < 0.1


def test_small_work_runs_in_place_and_large_or_unknown_work_runs_on_the_pool() -> None:
    from src.utils.cpu_pool import OFFLOAD_MIN_BYTES

    async def main() -> tuple[int, int, int, int]:
        here = threading.get_ident()
        small = await run_cpu(threading.get_ident, nbytes=OFFLOAD_MIN_BYTES - 1)
        large = await run_cpu(threading.get_ident, nbytes=OFFLOAD_MIN_BYTES)
        unknown = await run_cpu(threading.get_ident)
        return here, small, large, unknown

    here, small, large, unknown = asyncio.run(main())
    assert small == here
    assert large != here
    assert unknown != here


def test_offload_always_sends_small_work_to_the_pool_inside_its_block_only() -> None:
    async def go() -> tuple[int, int, int]:
        with offload_always():
            inside = await asyncio.create_task(run_cpu(threading.get_ident, nbytes=1))
        return inside, await run_cpu(threading.get_ident, nbytes=1), threading.get_ident()

    inside, after, loop_thread = asyncio.run(go())
    assert inside != loop_thread
    assert after == loop_thread


def test_a_failure_in_place_propagates_like_one_on_the_pool() -> None:
    def boom() -> None:
        raise ValueError('boom')

    async def main(nbytes: int | None) -> None:
        await run_cpu(boom, nbytes=nbytes)

    for nbytes in (1, None):
        with pytest.raises(ValueError, match='boom'):
            asyncio.run(main(nbytes))
