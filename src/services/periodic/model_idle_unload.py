"""``op.periodic.model_idle_unload``: unload the models that are turned off, and the base models that nobody has called
for a while.

Scheduled every 60 s, and at the sequencer's interval on a home footprint (``src/tasks/beat_schedule.py``). Each tick
first unloads the loaded models the server settings turn off: the engine loads its whole start list when it starts, so
a model that is off is back on the card after a restart, on every footprint.

The idle pass runs when ``OP_MODEL_IDLE_UNLOAD_S`` is above 0. Its rules are in :mod:`src.services.models.idle_unload`; this module wires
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
from src.clients.engine_control import CardClaimedError
from src.config.advisory_locks import MODEL_IDLE_UNLOAD
from src.config.footprint import sequencer_enabled
from src.config.settings import ServedModels
from src.core.logging import get_logger
from src.db.repos import model_residency as repo
from src.db.session import async_session_factory, deployment_tx
from src.domain import model_sets
from src.services.config_store.project_usage import (
    UnreadableRegionProfileError,
    active_region_profiles,
)
from src.services.models import idle_unload as rules, model_switch, residency
from src.services.models.model_control import ModelControlService
from src.services.models.model_unload_guard import region_detector_models
from src.services.periodic import home_sequencer
from src.services.periodic.runner import tick_lock
from src.utils.retry import RetryExhaustedError


logger = get_logger(__name__)


class _ModelServer:
    """The frame engine's repository index, statistics and model control as the pass asks for them."""

    def __init__(self) -> None:
        self._control = ModelControlService()

    async def _in_state(self, *states: str) -> frozenset[str]:
        index = await self._control.get_repository_index()
        return frozenset(
            str(e['name']) for e in index if e.get('name') and e.get('state') in states
        )

    async def ready_models(self) -> frozenset[str]:
        return await self._in_state('READY')

    async def on_card(self) -> frozenset[str]:
        return await self._in_state('READY', 'LOADING', 'UNLOADING')

    async def model_use(self, name: str) -> rules.ModelUse:
        return rules.use_from_statistics(await self._control.get_model_statistics(name))

    async def unload(self, name: str) -> None:
        done, message = await self._control.unload_model(name)
        if not done:
            raise rules.ModelUnloadError(message)

    async def load(self, name: str) -> None:
        # not ``load_model``, which unloads a READY model first: a call may have loaded it since the pass read the index
        try:
            await residency.prepare([name])
        except CardClaimedError:
            raise
        except RetryExhaustedError as exc:
            raise rules.ModelLoadError(str(exc)) from exc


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
    """One pass; returns what it did for the task's log line.

    Raises:
        ClaimActionError: the sequencer could not unload or load a model. The idle pass runs first, so a model
            that never loads does not keep the idle ones on the card.
        IdleUnloadError: an idle unload failed.
    """
    idle_s = model_residency.idle_unload_s()
    off = await residency.turned_off()
    result: dict[str, Any] = {}
    if gone := await model_switch.unload(sorted(off), idle_only=True):
        logger.info('model_turned_off_unloaded', unloaded=gone)
        result['turned_off'] = gone
    # a model turned off is not held by the start list, nor put back when a claim gives the card up
    start = model_residency.start_list()
    preloaded = frozenset(start) - off
    back = model_sets.put_back_list(start, encoder=ServedModels.CORE_ENCODER)
    frame_engine = _ModelServer()
    served: dict[str, Any] = {}
    if sequencer_enabled():
        served = await home_sequencer.serve(
            frame_engine, put_back=[name for name in back if name not in off]
        )
        result['sequencer'] = served
    # with a claim on the card (or the lock held elsewhere) the idle clock waits
    if idle_s and not (served.get('claims') or served.get('skipped')):
        result |= await _idle_pass(frame_engine, preloaded=preloaded, idle_s=idle_s)
    if failures := served.get('failures'):
        raise rules.ClaimActionError(failures)
    return result


async def _idle_pass(
    frame_engine: _ModelServer, *, preloaded: frozenset[str], idle_s: int
) -> dict[str, Any]:
    """Unload the models that nobody has called for ``idle_s`` seconds."""
    try:
        protected = region_detector_models((await active_region_profiles()).values())
    except UnreadableRegionProfileError as exc:
        logger.warning('model_idle_unload_refused', reason=str(exc))
        return {'skipped': f'{exc}, so the models a profile runs are not known'}
    async with tick_lock(MODEL_IDLE_UNLOAD, 0) as held:
        if not held:
            return {'skipped': 'busy'}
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
    return report.as_dict()
