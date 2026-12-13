"""The counter read acts as the system, so it works before any caller's actor is bound.

``lookup_key`` reads the counters during API-key sign-in, before an actor exists; the database refuses a
transaction with no actor (``actor_not_set``), which the watch logged as ``counter_watch_read_failed`` on every
phone upload hook. The test records the actor the read statement runs under, with no actor bound.
"""

from __future__ import annotations

import asyncio
import contextvars
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from src.db import session as session_mod
from src.db.session import Actor, current_actor
from src.services.projects import counter_watch


if TYPE_CHECKING:
    import pytest


def test_the_counter_read_runs_as_the_system_with_no_actor_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)
    seen: list[Actor | None] = []

    class FakeSession:
        def __init__(self, _engine: Any) -> None:
            pass

        def __enter__(self) -> FakeSession:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    @contextmanager
    def fake_tx(session: FakeSession, _reason: str) -> Any:
        yield session

    def fake_read(_session: FakeSession, names: Any) -> dict[str, int]:
        seen.append(current_actor())
        return dict.fromkeys(names, 1)

    monkeypatch.setattr(counter_watch, 'get_poll_engine', lambda: object())
    monkeypatch.setattr(counter_watch, 'Session', FakeSession)
    monkeypatch.setattr(counter_watch, 'sync_deployment_tx', fake_tx)
    monkeypatch.setattr(counter_watch.counters, 'read_counters_sync', fake_read)

    values = contextvars.Context().run(
        asyncio.run, asyncio.to_thread(counter_watch.read_from_database, ['a'])
    )

    assert values == {'a': 1}
    assert seen == [Actor('system', None, 'counter watch')]
