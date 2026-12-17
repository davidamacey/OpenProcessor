"""The sign-in settings are read as the system, so the public sign-in routes answer before anyone is known.

``GET /curation/auth/status``, ``POST /curation/auth/login``, the setup link and single sign-on take the sign-in
section of the server settings as a dependency, on a request that has no actor yet. The database refuses a
transaction with no actor (``actor_not_set``): a fresh 0.8.0 install answered 500 ``internal_isolation_error`` on
every one of them, so nobody could set up or sign in. A process whose cache a signed-in request had filled hid it.
The test reads the section in an empty context, as a request task starts, with no cache, and records the actor the
settings row is read under.
"""

from __future__ import annotations

import asyncio
import contextvars
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.core import sign_in_settings
from src.db import session as session_mod
from src.db.repos import server_settings as repo
from src.db.session import Actor, current_actor
from src.services.accounts import credentials
from src.services.server_settings import store


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest


class _NoCounter:
    async def revision(self, _name: str) -> None:
        return None


def test_the_sign_in_section_is_read_as_the_system_with_no_actor_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)
    seen: list[Actor | None] = []

    class FakeSession:
        async def __aenter__(self) -> FakeSession:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

    @asynccontextmanager
    async def fake_scoped(session: FakeSession, _scope: Any) -> AsyncIterator[FakeSession]:
        yield session

    async def fake_read(_session: FakeSession) -> None:
        seen.append(current_actor())

    for module in (store, credentials):
        monkeypatch.setattr(module, 'async_session_factory', lambda: FakeSession)
    monkeypatch.setattr(session_mod, '_scoped', fake_scoped)
    monkeypatch.setattr(store, 'get_counter_watch', _NoCounter)
    monkeypatch.setattr(repo, 'read', fake_read)

    loaded = contextvars.Context().run(asyncio.run, sign_in_settings.sign_in_loaded())

    assert loaded.revision == repo.NO_ROW
    assert seen == [Actor('system', None, 'accounts: sign-in settings')]
