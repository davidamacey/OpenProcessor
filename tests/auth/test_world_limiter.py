"""The in-memory limiter of the sign-in tests must survive the event loop of each request.

``TestClient`` without ``with`` runs every request in a new event loop. The expiry task of the
``limits`` memory storage holds a lock across a thread call, so under host load a request ended while
it was held, and the next request failed with ``Lock is bound to a different event loop`` (a 500).
"""

from __future__ import annotations

import asyncio

from _world import new_memory_storage


def _hold_a_contended_lock_then_end_the_loop(storage: object) -> None:
    async def holder() -> None:
        async with storage.locks['k']:  # type: ignore[attr-defined]
            await asyncio.sleep(3600)

    async def waiter() -> None:
        async with storage.locks['k']:  # type: ignore[attr-defined]
            pass

    loop = asyncio.new_event_loop()
    first = loop.create_task(holder())
    loop.run_until_complete(asyncio.sleep(0))
    second = loop.create_task(waiter())
    loop.run_until_complete(asyncio.sleep(0))
    assert not first.done()
    del second  # contended on the stock storage, free on the test's
    loop.close()  # the tasks are abandoned, as a request's loop is when a portal ends


def test_a_second_event_loop_is_not_refused_by_a_lock_of_the_first() -> None:
    storage = new_memory_storage()
    _hold_a_contended_lock_then_end_the_loop(storage)

    assert asyncio.run(storage.acquire_entry('k', 5, 60)) is True
