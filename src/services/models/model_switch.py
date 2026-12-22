"""Turning a model off (``PATCH /curation/admin/settings``, section ``models``): which names the change may add,
and the unload of the ones it added.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.logging import get_logger
from src.services.models import model_catalog, model_unload_guard
from src.services.models.model_control import ModelControlService
from src.services.server_settings import store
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


async def check_turn_off(turned_off: Collection[str]) -> list[str]:
    """The names ``turned_off`` adds to the stored list; raises unless every one may be turned off. A name
    already stored stays valid, so a list that holds a deleted model can still be saved."""
    if not turned_off:
        return []
    stored = (await store.current()).models.turned_off
    added = sorted(set(turned_off) - set(stored))
    if not added:
        return []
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
    return added


async def unload(names: Sequence[str]) -> None:
    """Unload the loaded models of ``names``, through the guard of the unload route. The setting is already
    saved, so a model the engine will not give up now is logged; it goes when the card needs the room."""
    if not names:
        return
    control = ModelControlService()
    try:
        ready = {
            row['name'] for row in await control.get_repository_index() if row['state'] == 'READY'
        }
    except UpstreamError as exc:
        logger.warning('model_switch_index_unreadable', models=list(names), error=str(exc))
        return
    for name in names:
        if name not in ready:
            continue
        try:
            await model_unload_guard.check_unload(name, force=True, switching_off=True)
        except model_unload_guard.UnloadRefusedError as exc:
            logger.warning('model_switch_unload_refused', model=name, reason=exc.detail)
            continue
        done, message = await control.unload_model(name)
        if not done:
            logger.warning('model_switch_unload_failed', model=name, reason=message)
