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
from src.config.settings import ServedModels
from src.core.exceptions import RequestRejectedError
from src.domain import model_sets
from src.schemas.curation.config_common import ResidentModel, error_body
from src.services.models import card_claim, idle_unload as rules
from src.services.models.server_status import read_engine_memory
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


async def resident_models(keep: Collection[str]) -> list[ResidentModel]:
    """Each model the engine holds loaded, its size and whether :func:`make_room` could take it for a call
    that keeps ``keep``.

    Raises:
        EngineControlError: the engine cannot be asked.
    """
    control = engine_control.EngineControl()
    ready = sorted({row['name'] for row in await control.index() if row['state'] == 'READY'})
    memory = await read_engine_memory()
    held: list[ResidentModel] = []
    for name in ready:
        use = rules.use_from_statistics(await control.statistics(name))
        held_by = None
        if name in keep:
            held_by = 'in_callers_list'
        elif rules.in_use(use.last_inference_ms, time.time()):
            held_by = 'in_use'
        size = None if memory is None else memory.model_bytes.get(name)
        entry = model_sets.entry_of(name, encoder=ServedModels.CORE_ENCODER)
        held.append(
            ResidentModel(
                name=name,
                mib=None if size is None else -(-size // (1024 * 1024)),
                model_set=entry.model_set,
                evictable=held_by is None,
                held_by=held_by,
            )
        )
    return held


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


def load_rule(*, for_person: bool) -> model_residency.MayLoad | None:
    """What is asked before a load: nothing for a call a person makes, whether a job holds the card for
    everything else (:func:`src.services.models.card_claim.may_load`)."""
    return None if for_person else card_claim.may_load


async def prepare(
    models: Iterable[str], *, keep: Collection[str] = (), for_person: bool = False
) -> list[str]:
    """Each of ``models`` READY on the engine; the names that were loaded. None of them, and none of ``keep``,
    is unloaded to make room for another. A load that fails raises. It does not ask which models
    are off: a call for a person is refused before it (:func:`refuse_off`), a job leaves their stages out at its start.

    Raises:
        CardClaimedError: a job holds the card and this is not a person's call (``for_person``).
        EngineControlError: the engine refused a load or could not be asked.
    """
    return await model_residency.load_unloaded(
        tuple(models), keep=keep, make_room=make_room, may_load=load_rule(for_person=for_person)
    )


async def prepare_for_call(models: Iterable[str], *, for_person: bool) -> list[str]:
    """:func:`prepare` for a call that is about to run on the engine.

    Raises:
        EngineUnavailableError: the engine could not be asked (it is down), or a job holds the card.
        EngineControlError: it refused a load (the card is full).
    """
    from src.core.exceptions import EngineUnavailableError  # src.core imports this package

    try:
        return await prepare(models, for_person=for_person)
    except engine_control.EngineControlError as exc:
        if exc.refused:
            raise
        raise EngineUnavailableError('the image engine did not answer') from exc
