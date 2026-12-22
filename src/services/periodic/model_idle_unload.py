"""``op.periodic.model_idle_unload``: unload the base models of the frame engine that nobody has called for a while.

Scheduled every 60 s only under ``OP_MODEL_ON_DEMAND=true`` with ``OP_MODEL_IDLE_UNLOAD_S`` above 0
(``src/tasks/beat_schedule.py``). The rules are in :mod:`src.services.models.idle_unload`; this module wires
them to the model servers' control APIs (``src/services/models/model_control.py``) and to the marker, ``deployment_settings('model_residency')``
(``src/db/repos/model_residency.py``), under the ``MODEL_IDLE_UNLOAD`` advisory lock so two ticks never run a
pass together.

A model that any project's active region profile names as its detector is never unloaded (the plate detector is
both a base model and a region detector); a stored profile that no longer decodes stops the pass, as it stops a
model delete.

``OP_MODEL_PRELOAD`` unset means the frame engine loaded its stock list, which this process cannot tell from the
models a footprint left out: the pass refuses to guess and does nothing, loudly.

On the home footprints the same tick first runs the home GPU sequencer
(:mod:`src.services.periodic.home_sequencer`), which serves the GPU claims under the ``GPU_ARBITER`` lock; while a
claim runs every base model is off the card, so the idle pass has nothing to do and is skipped.
"""

from __future__ import annotations

import time
from typing import Any

from src.clients import model_residency
from src.config.advisory_locks import MODEL_IDLE_UNLOAD
from src.config.footprint import sequencer_enabled
from src.core.logging import get_logger
from src.db.repos import model_residency as repo
from src.db.session import async_session_factory, deployment_tx
from src.services.config_store.project_usage import (
    UnreadableRegionProfileError,
    active_region_profiles,
)
from src.services.models import idle_unload as rules
from src.services.models.model_control import ModelControlService
from src.services.models.model_unload_guard import region_detector_models
from src.services.periodic import home_sequencer
from src.services.periodic.runner import tick_lock


logger = get_logger(__name__)


class _ModelServer:
    """The frame engine's repository index, statistics and model control as the pass asks for them."""

    def __init__(self) -> None:
        self._control = ModelControlService()

    async def ready_models(self) -> frozenset[str]:
        index = await self._control.get_repository_index()
        return frozenset(
            str(e['name']) for e in index if e.get('name') and e.get('state') == 'READY'
        )

    async def model_use(self, name: str) -> rules.ModelUse:
        return rules.use_from_statistics(await self._control.get_model_statistics(name))

    async def unload(self, name: str) -> None:
        done, message = await self._control.unload_model(name)
        if not done:
            raise rules.ModelUnloadError(message)

    async def load(self, name: str) -> None:
        done, message = await self._control.load_model(name)
        if not done:
            raise rules.ModelLoadError(message)


class _DatabaseMarkers:
    """The markers as the one document of their own key (an empty set is stored as ``{}``)."""

    async def read(self) -> dict[str, rules.Marker]:
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'model idle unload read'),
        ):
            value = await session.run_sync(repo.read_value)
        return rules.markers_from_json(value)

    async def write(self, markers: dict[str, rules.Marker]) -> None:
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'model idle unload write'),
        ):
            body = {name: m.to_json() for name, m in markers.items()}
            await session.run_sync(lambda s: repo.write_value(s, body))


async def tick() -> dict[str, Any]:
    """One pass; returns what it did for the task's log line. An unload that fails raises."""
    idle_s = model_residency.idle_unload_s()
    sequencer = sequencer_enabled()
    if not model_residency.on_demand() or (idle_s == 0 and not sequencer):
        return {'skipped': 'idle unload is off'}
    preloaded = model_residency.preloaded_models()
    if preloaded is None:
        logger.warning('model_idle_unload_refused', reason='OP_MODEL_PRELOAD is not set')
        return {'skipped': 'OP_MODEL_PRELOAD is not set, so the resident models are not known'}
    frame_engine = _ModelServer()
    result: dict[str, Any] = {}
    if sequencer:
        served = await home_sequencer.serve(frame_engine, preloaded=preloaded)
        result['sequencer'] = served
        if served.get('claims') or served.get('skipped'):
            return result  # a claim holds the card (or the lock): the idle clock waits
    if idle_s == 0:
        return result
    try:
        protected = region_detector_models((await active_region_profiles()).values())
    except UnreadableRegionProfileError as exc:
        logger.warning('model_idle_unload_refused', reason=str(exc))
        return {**result, 'skipped': f'{exc}, so the models a profile runs are not known'}
    async with tick_lock(MODEL_IDLE_UNLOAD, 0) as held:
        if not held:
            return {**result, 'skipped': 'busy'}
        report = await rules.run_pass(
            frame_engine,
            _DatabaseMarkers(),
            preloaded=preloaded,
            idle_s=idle_s,
            now=time.time(),
            protected=protected,
        )
    if report.unloaded:
        logger.info('model_idle_unload_done', unloaded=report.unloaded)
    return {**result, **report.as_dict()}
