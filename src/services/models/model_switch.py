"""Turning a model off (``PATCH /curation/admin/settings``, section ``models``): which names the change may add,
and the unload of the models that are off.

The check runs in the transaction of the save, under the ``MODEL_CHOICE`` advisory lock and on what is committed
(:func:`src.services.server_settings.service.save`). The activation of an ingest or region profile takes the same lock
shared and reads the stored list again (:func:`src.services.config_store.activation_models.refuse_models_off`), so the
two never both succeed for one model.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.services.models import model_catalog, model_unload_guard
from src.services.models.idle_unload import in_use, use_from_statistics
from src.services.models.model_control import ModelControlService
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


logger = get_logger(__name__)


class UnknownModelError(ValueError):
    """A name the model catalog does not list."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)
        super().__init__(f'not a model of this server: {", ".join(self.names)}')


class ModelKeptOnError(ValueError):
    """A model something in force runs, or a deployment switch decides."""

    def __init__(self, model: str, reason: str) -> None:
        self.model = model
        super().__init__(f'{model} cannot be turned off. {reason}')


async def check_turn_off(turned_off: Collection[str], *, stored: Collection[str]) -> None:
    """Raises unless every name ``turned_off`` adds to the ``stored`` list may be turned off. A name already stored
    stays valid, so a list that holds a deleted model can still be saved."""
    added = sorted(set(turned_off) - set(stored))
    if not added:
        return
    unknown = sorted(set(added) - await model_catalog.known_names())
    if unknown:
        raise UnknownModelError(unknown)
    facts = await model_catalog.profile_facts()
    for name in added:
        reason = model_catalog.lock_reason(
            name, facts, faces_off=model_catalog.faces_hold_off(name)
        )
        if reason is not None:
            raise ModelKeptOnError(name, reason)


async def unload(names: Sequence[str], *, idle_only: bool = False) -> list[str]:
    """Unload the loaded models of ``names`` (the models that are off), through the guard of the unload route; the
    names it unloaded. A model the engine will not give up now is logged, and the periodic pass asks again
    (:mod:`src.services.periodic.model_idle_unload`). That pass sets ``idle_only``, so a job that began before the
    model was turned off is not made to load it again on each photo."""
    if not names:
        return []
    control = ModelControlService()
    try:
        ready = {
            row['name'] for row in await control.get_repository_index() if row['state'] == 'READY'
        }
    except UpstreamError as exc:
        logger.warning('model_switch_index_unreadable', models=list(names), error=str(exc))
        return []
    gone: list[str] = []
    for name in names:
        if name not in ready:
            continue
        if idle_only:
            use = use_from_statistics(await control.get_model_statistics(name))
            if in_use(use.last_inference_ms, time.time()):
                continue
        try:
            await model_unload_guard.check_unload(name, force=True, switching_off=True)
        except model_unload_guard.UnloadRefusedError as exc:
            logger.warning('model_switch_unload_refused', model=name, reason=exc.detail)
            continue
        done, message = await control.unload_model(name)
        if not done:
            logger.warning('model_switch_unload_failed', model=name, reason=message)
            continue
        gone.append(name)
    return gone
