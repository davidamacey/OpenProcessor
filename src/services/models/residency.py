"""The one entry that makes models ready on the frame engine.

A model that is not loaded is loaded (:mod:`src.clients.model_residency`). When the card cannot hold it, the
least recently used idle model the engine holds is unloaded and the load tried again
(:func:`src.services.models.idle_unload.make_room`): every model loads again on its next use, so any of them
may go, an uploaded or promoted one too, but never one of the caller's own list (``keep``).

A call that names a model the server settings turned off is refused ``model_disabled`` (:func:`refuse_off`)
before anything is loaded; a job already running reads the setting once, at its start.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from src.clients import engine_control, model_residency
from src.core.exceptions import RequestRejectedError
from src.schemas.curation.config_common import error_body
from src.services.models import idle_unload as rules
from src.services.server_settings import store as server_settings_store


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


async def turned_off() -> frozenset[str]:
    """The models the server settings turn off, read once per call."""
    return frozenset((await server_settings_store.current()).models.turned_off)


def refuse_off(models: Iterable[str], off: Collection[str]) -> None:
    """Raises:
    RequestRejectedError: 409 ``model_disabled``, naming the first of ``models`` that is in ``off``.
    """
    named = next((name for name in models if name in off), None)
    if named is not None:
        message = f'The model {named} is turned off. Turn it on under Models.'
        raise RequestRejectedError(409, error_body('model_disabled', message, model=named))


async def prepare(
    models: Iterable[str], *, keep: Collection[str] = (), off: Collection[str] = ()
) -> list[str]:
    """Each of ``models`` READY on the engine; the names that were loaded. None of them, and none of ``keep``,
    is unloaded to make room for another. A load that fails raises. A caller that names a model for a person
    passes ``off`` (:func:`turned_off`): one of those is refused and nothing is loaded."""
    wanted = tuple(models)
    refuse_off(wanted, off)
    return await model_residency.load_unloaded(wanted, keep=keep, make_room=make_room)
