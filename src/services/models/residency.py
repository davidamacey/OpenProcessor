"""The one entry that makes models ready on the frame engine.

A model that is not loaded is loaded (:mod:`src.clients.model_residency`). When the card cannot hold it, the
least recently used idle model the engine holds is unloaded and the load tried again
(:func:`src.services.models.idle_unload.make_room`): every model loads again on its next use, so any of them
may go, an uploaded or promoted one too, but never one of the caller's own list (``keep``).
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from src.clients import engine_control, model_residency
from src.services.models import idle_unload as rules


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable


async def _room(control: rules.RoomControl, wanted: str, keep: Collection[str]) -> list[str]:
    candidates = [
        r['name'] for r in await control.index() if model_residency.loads_on_demand(r['name'])
    ]
    return await rules.make_room(control, wanted, keep, candidates, now=time.time())


async def make_room(wanted: str, keep: Collection[str]) -> list[str]:
    """The :class:`~src.clients.model_residency.MakeRoom` policy of the async callers."""
    return await _room(engine_control.EngineControl(), wanted, keep)


def make_room_sync(url: str) -> model_residency.MakeRoomSync:
    """The policy of a sync caller on the engine at ``url``; it runs on the caller's own worker thread."""

    def policy(wanted: str, keep: Collection[str]) -> list[str]:
        # imported here: it imports tritonclient, which the Celery app must not load at import
        from src.clients.model_client_manager import ModelClientManager

        control = engine_control.SyncEngineControl(ModelClientManager.get_sync_client(url))
        return asyncio.run(_room(control, wanted, keep))

    return policy


async def prepare(models: Iterable[str], *, keep: Collection[str] = ()) -> list[str]:
    """Each of ``models`` READY on the engine; the names that were loaded. None of them, and none of ``keep``,
    is unloaded to make room for another. A load that fails raises."""
    return await model_residency.load_unloaded(models, keep=keep, make_room=make_room)


async def prepare_for_call(models: Iterable[str]) -> list[str]:
    """:func:`prepare` for a call that is about to run on the engine.

    Raises:
        EngineUnavailableError: the engine could not be asked (it is down).
        EngineControlError: it refused a load (the card is full).
    """
    from src.core.exceptions import EngineUnavailableError  # src.core imports this package

    try:
        return await prepare(models)
    except engine_control.EngineControlError as exc:
        if exc.refused:
            raise
        raise EngineUnavailableError('the image engine did not answer') from exc
