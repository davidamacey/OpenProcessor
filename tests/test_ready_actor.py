"""``/ready`` runs its database probes as the system (chapter 13: an unbound actor is refused ``actor_not_set``).

The probe has no caller to act as: ``/ready`` is open, so the readiness body binds the system actor around the
probes that read the database (the built-in library check, the stored face data count). Without it the first
live install answered 503 ``actor_not_set`` for ever. The test runs the body in an empty context, as a request
task starts, and records the actor each probe sees.
"""

from __future__ import annotations

import asyncio
import contextvars
from typing import TYPE_CHECKING

from src.db import session as session_mod
from src.db.session import Actor, current_actor


if TYPE_CHECKING:
    import pytest


def test_the_readiness_probes_read_the_database_as_the_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers import health
    from src.services import core_library

    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)
    seen: dict[str, Actor | None] = {}

    async def up(_name: str = '') -> tuple[bool, str]:
        return True, 'ok'

    async def core_problem() -> None:
        seen['core_library'] = current_actor()

    async def face_counts() -> object:
        seen['faces'] = current_actor()
        raise TimeoutError

    async def models() -> tuple[bool, str, list[dict[str, str]]]:
        return True, 'ok', []

    monkeypatch.setattr(health, '_probe_dependency', up)
    monkeypatch.setattr(health, '_probe_triton', up)
    monkeypatch.setattr(health, '_probe_required_models', models)
    monkeypatch.setattr(health, 'faces_enabled', lambda: False)
    monkeypatch.setattr(health, 'stored_face_counts', face_counts)
    monkeypatch.setattr(core_library, 'core_library_problem', core_problem)

    status, payload = contextvars.Context().run(asyncio.run, health.readiness_payload())

    assert status in {200, 503}, payload
    assert seen == {
        'core_library': Actor('system', None, 'readiness probe'),
        'faces': Actor('system', None, 'readiness probe'),
    }
