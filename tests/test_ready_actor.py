"""``/ready`` runs its database probes as the system (chapter 13: an unbound actor is refused ``actor_not_set``).

The probe has no caller to act as: ``/ready`` is open, so the readiness body binds the system actor around the
probes that read the database (the built-in library check, the stored face data count and the stored
OpenTranscribe link: a live ``/health`` said ``link state unknown: ProgrammingError``, which is that refusal read
as a SQLSTATE 42501 error). Without it the first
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


def _stub_probes(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Actor | None]) -> None:
    """Every dependency of ``readiness_payload`` answers at once; the database readers record their actor."""
    from src.routers import health
    from src.services import core_library
    from src.services.library.video import transcript_link

    monkeypatch.setattr(session_mod._PROCESS, 'actor', None)

    async def up(_name: str = '') -> tuple[bool, str]:
        return True, 'ok'

    async def core_problem() -> None:
        seen['core_library'] = current_actor()

    async def face_counts() -> object:
        seen['faces'] = current_actor()
        raise TimeoutError

    async def models() -> tuple[bool, str, list[dict[str, str]]]:
        return True, 'ok', []

    async def transcript_entry() -> dict[str, object]:
        seen['opentranscribe'] = current_actor()
        return {}

    monkeypatch.setattr(health, '_probe_dependency', up)
    monkeypatch.setattr(health, '_probe_frame_engine', up)
    monkeypatch.setattr(health, '_probe_required_models', models)
    monkeypatch.setattr(health, 'faces_enabled', lambda: False)
    monkeypatch.setattr(health, 'stored_face_counts', face_counts)
    monkeypatch.setattr(core_library, 'core_library_problem', core_problem)
    monkeypatch.setattr(transcript_link, 'health_entry', transcript_entry)


def test_the_readiness_probes_read_the_database_as_the_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers import health

    seen: dict[str, Actor | None] = {}
    _stub_probes(monkeypatch, seen)

    status, payload = contextvars.Context().run(asyncio.run, health.readiness_payload())

    assert status in {200, 503}, payload
    system = Actor('system', None, 'readiness probe')
    assert seen == {'core_library': system, 'faces': system, 'opentranscribe': system}
