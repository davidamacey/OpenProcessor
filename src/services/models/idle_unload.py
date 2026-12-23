"""Idle unload: free the GPU memory of a model nobody has called for a while.

A model the engine did not preload loads when a client is about to call it (``src/services/models/residency.py``), so a
card holds what the work in hand needs. This is the timer half, the one Immich's ``MACHINE_LEARNING_MODEL_TTL`` is for
the model server: a model that has been idle for ``OP_MODEL_IDLE_UNLOAD_S`` is unloaded through the engine's model
control API (``RepositoryModelUnload``), and the next call loads it again.

**The timer takes every READY model but the start list and the profiles' own.** A model of ``OP_MODEL_PRELOAD`` and a
model an active region profile names are never unloaded by it; every other model of the repository loads again on its
next call, an uploaded or promoted one too.

**Idle has two clocks.** The engine's statistics report ``last_inference`` per model, but a model that was loaded and
never called reports none. So a "loaded since" marker is kept: the first pass that sees a model READY records the time
and the model's ``inference_count``, and the idle time of a model is ``now - max(last_inference, loaded_since)``. A model
is unloaded only when that is past the limit and its ``inference_count`` is the one the previous pass recorded (the quiet
check: a model that served a call since the last pass is kept). The marker is rewritten only when an entry is new,
removed or its count changed.

The engine client and the marker store are injected, so the pass is a function of what they answer. An unload that fails
is not hidden: the pass finishes the other models, keeps the marker of the one that failed and raises
:class:`IdleUnloadError` with every failure.

**Claim actions (the home GPU sequencer).** On ``tiny`` and ``small`` a GPU job (train, probe, bake-off, render)
shares the one card with the engine, so while a claim runs :func:`serve_claims` takes every READY model off it, the
preloaded and the protected ones too, except what the claim needs: each loads again on its next use. When the claims end
it puts back what an ingest needs and then the rest of the start list
(:func:`src.domain.model_sets.put_back_list`), within :data:`RESTORE_BUDGET_S` a pass,
because the engine loads one model at a time and a call's own load waits its turn; any other model comes back on the next call, as after an idle unload. The caller
(``src/services/periodic/home_sequencer.py``) holds the queues, records the confirmation and takes the advisory lock;
this module only talks to the engine.

**Make room.** When the card refuses a load, :func:`make_room` unloads the least recently used model that has
been idle for :data:`EVICT_IDLE_FLOOR_S` by the engine's own ``last_inference`` (the last answered call, or the
load when none was answered since). It reads the engine and nothing else: no marker, no database, no lock.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from src.clients.engine_control import CardClaimedError
from src.clients.model_residency import loads_on_demand
from src.core.logging import get_logger
from src.core.metrics import OP_MODEL_EVICTIONS_TOTAL


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

logger = get_logger(__name__)

#: A model used, or loaded, less than this long ago is never unloaded to make room, so two callers cannot
#: take each other's fresh load off the card.
EVICT_IDLE_FLOOR_S = 30.0

#: A pass that puts models back starts no further load after this long: the rest stay on the record for the next pass,
#: which the caller asks for at once.
#: Below the tick's soft time limit (``src/tasks/periodic.py``), so that the outcome of a slow pass is recorded.
RESTORE_BUDGET_S = 30.0


class IdleUnloadError(RuntimeError):
    """One or more unloads failed; ``failures`` maps each model to the server's answer."""

    def __init__(self, failures: Mapping[str, str]) -> None:
        self.failures = dict(failures)
        super().__init__(
            'idle unload failed for ' + '; '.join(f'{m}: {why}' for m, why in self.failures.items())
        )


class ModelUnloadError(RuntimeError):
    """The model server refused or failed one unload."""


class ModelLoadError(RuntimeError):
    """The model server refused or failed one load."""


class ClaimActionError(RuntimeError):
    """One or more unloads or loads of a claim pass failed; ``failures`` maps each model to the answer."""

    def __init__(self, failures: Mapping[str, str]) -> None:
        self.failures = dict(failures)
        super().__init__(
            'claim pass failed for ' + '; '.join(f'{m}: {why}' for m, why in self.failures.items())
        )


@dataclass(frozen=True)
class ModelUse:
    """What the frame engine's statistics say of one model: the count of successful inferences and the time of the
    last one in milliseconds since the epoch (0 for a model that never served one)."""

    inference_count: int
    last_inference_ms: int


@dataclass(frozen=True)
class Marker:
    """One READY model: when a pass first saw it and the ``inference_count`` of the last pass."""

    since: float
    count: int

    def to_json(self) -> dict[str, float | int]:
        return {'since': self.since, 'count': self.count}


def markers_from_json(raw: Any) -> dict[str, Marker]:
    """The markers of the stored document (``deployment_settings('model_residency')``); an entry that
    does not parse is dropped, so the model starts a new idle period (a wrong marker could only unload a model
    early, never keep one for ever)."""
    markers: dict[str, Marker] = {}
    for name, entry in raw.items() if isinstance(raw, dict) else ():
        try:
            markers[str(name)] = Marker(float(entry['since']), int(entry['count']))
        except (KeyError, TypeError, ValueError):
            continue
    return markers


def use_from_statistics(payload: Mapping[str, Any]) -> ModelUse:
    """The use of a model from the statistics extension's answer (``model_stats``: one entry per version;
    ``last_inference`` and ``inference_count`` are unsigned 64-bit, which JSON may carry as strings)."""
    count = 0
    last = 0
    for entry in payload.get('model_stats') or ():
        count += int(entry.get('inference_count') or 0)
        last = max(last, int(entry.get('last_inference') or 0))
    return ModelUse(count, last)


class ResidencyServer(Protocol):
    async def ready_models(self) -> frozenset[str]:
        """The names with a READY version, from the repository index."""
        ...

    async def model_use(self, name: str) -> ModelUse: ...

    async def unload(self, name: str) -> None:
        """Raises :class:`ModelUnloadError` when the server does not unload the model."""
        ...


class MarkerStore(Protocol):
    async def read(self) -> dict[str, Marker]: ...

    async def write(self, markers: dict[str, Marker]) -> None: ...


@dataclass
class PassReport:
    unloaded: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[str]]:
        return {'unloaded': self.unloaded, 'kept': self.kept}


async def run_pass(
    frame_engine: ResidencyServer,
    store: MarkerStore,
    *,
    preloaded: Collection[str],
    idle_s: float,
    now: float,
    protected: Collection[str] = (),
) -> PassReport:
    """One idle-unload pass: unload the READY models that are not preloaded, not protected, idle past ``idle_s``
    and quiet since the last pass. ``protected`` is what an active region profile names.

    Raises:
        IdleUnloadError: an unload failed (the others were done and the markers are stored).
        UpstreamError: the frame engine cannot be asked; nothing was unloaded and nothing stored.
    """
    held = set(preloaded) | set(protected)
    candidates = sorted(n for n in await frame_engine.ready_models() - held if loads_on_demand(n))
    marks = await store.read()
    fresh: dict[str, Marker] = {}
    report = PassReport()
    failures: dict[str, str] = {}
    for name in candidates:
        use = await frame_engine.model_use(name)
        mark = marks.get(name)
        if mark is None:
            fresh[name] = Marker(now, use.inference_count)
        elif use.inference_count != mark.count:
            fresh[name] = Marker(mark.since, use.inference_count)
        elif now - max(use.last_inference_ms / 1000.0, mark.since) < idle_s:
            fresh[name] = mark
        else:
            try:
                await frame_engine.unload(name)
            except ModelUnloadError as exc:
                failures[name] = str(exc)
                fresh[name] = mark
                continue
            report.unloaded.append(name)
            continue
        report.kept.append(name)
    if fresh != marks:
        await store.write(fresh)
    if failures:
        raise IdleUnloadError(failures)
    return report


class SequencedServer(ResidencyServer, Protocol):
    async def on_card(self) -> frozenset[str]:
        """The names that hold card memory: READY, on their way up (LOADING) or on their way down (UNLOADING)."""
        ...

    async def load(self, name: str) -> None:
        """Make the model READY; one that a call loaded in the meantime is left as it is.

        Raises:
            CardClaimedError: a job reserved the card meanwhile.
            ModelLoadError: the server does not load the model.
        """
        ...


@dataclass
class ClaimReport:
    """What a claim pass did. ``off`` is the models the sequencer still holds off the card (for the record)."""

    unloaded: list[str] = field(default_factory=list)
    loaded: list[str] = field(default_factory=list)
    off: tuple[str, ...] = ()
    failures: dict[str, str] = field(default_factory=dict)
    still_on: tuple[str, ...] = ()
    """The models a claim does not need that hold card memory after its pass: a load or an unload still running, or
    one a call loaded during the pass. The next pass takes them."""

    @property
    def confirmed(self) -> bool:
        """Every model the claims do not need is off the card."""
        return not self.failures and not self.still_on

    def as_dict(self) -> dict[str, list[str]]:
        return {'unloaded': self.unloaded, 'loaded': self.loaded}


async def serve_claims(
    frame_engine: SequencedServer,
    *,
    claimed: bool,
    put_back: Sequence[str],
    off: Collection[str],
    needed: Collection[str] = (),
    clock: Callable[[], float] = time.monotonic,
) -> ClaimReport:
    """One claim pass: with ``claimed`` take the READY models the claims do not need off the card; without it put
    back the models the sequencer took that ``put_back`` names, in its order.

    ``off`` is what the previous pass recorded. No claim kind calls an engine model today, so ``needed`` is empty
    for every caller; it is the seam for the first one that does.

    Raises:
        UpstreamError: the frame engine cannot be asked; nothing was done.
    """
    ready = await frame_engine.ready_models()
    report = ClaimReport()
    still_off = set(off)
    if claimed:
        for name in sorted(n for n in ready - set(needed) if loads_on_demand(n)):
            try:
                await frame_engine.unload(name)
            except ModelUnloadError as exc:
                report.failures[name] = str(exc)
                continue
            report.unloaded.append(name)
            still_off.add(name)
        left = await frame_engine.on_card() - set(needed) - set(report.failures)
        report.still_on = tuple(sorted(n for n in left if loads_on_demand(n)))
    else:
        still_off &= set(put_back) - ready  # any other model: the next call loads it
        started = clock()
        for name in [n for n in put_back if n in still_off]:
            if clock() - started >= RESTORE_BUDGET_S:
                break
            try:
                await frame_engine.load(name)
            except CardClaimedError:
                break  # the next pass serves that claim; what is left stays on the record
            except ModelLoadError as exc:
                report.failures[name] = str(exc)
                continue
            report.loaded.append(name)
            still_off.discard(name)
    report.off = tuple(sorted(still_off))
    return report


class RoomControl(Protocol):
    """What making room asks of the engine: :class:`~src.clients.engine_control.EngineControl`, or
    :class:`~src.clients.engine_control.SyncEngineControl` on the sync path."""

    async def index(self) -> list[dict[str, str]]: ...

    async def statistics(self, name: str) -> dict[str, Any]: ...

    async def unload(self, name: str) -> None:
        """Raises :class:`~src.clients.engine_control.EngineControlError` when the engine refuses."""
        ...


def in_use(last_inference_ms: int, now: float) -> bool:
    """Whether a model was used, or loaded, too recently to be unloaded to make room."""
    return now - last_inference_ms / 1000.0 < EVICT_IDLE_FLOOR_S


async def make_room(
    control: RoomControl,
    wanted: str,
    keep: Collection[str],
    candidates: Collection[str],
    *,
    now: float,
) -> list[str]:
    """Unload one model so that ``wanted`` can be loaded: of the ``candidates`` that are READY, not in
    ``keep`` and idle for :data:`EVICT_IDLE_FLOOR_S`, the least recently used. The names it unloaded, an
    empty list when none is left to take. A model the engine will not unload because a call holds it
    (``FAILED_PRECONDITION``) is passed over for the next one.

    Raises:
        EngineControlError: the engine cannot be asked, or an unload failed for another reason.
    """
    from src.clients.engine_control import EngineControlError

    ready = {row['name'] for row in await control.index() if row['state'] == 'READY'}
    idle: list[tuple[int, str]] = []
    for name in (ready & set(candidates)) - set(keep) - {wanted}:
        last_ms = use_from_statistics(await control.statistics(name)).last_inference_ms
        if not in_use(last_ms, now):
            idle.append((last_ms, name))
    for _last_ms, name in sorted(idle):
        try:
            await control.unload(name)
        except EngineControlError as exc:
            if 'FAILED_PRECONDITION' not in exc.status:
                raise
            logger.info('model_in_use_not_evicted', model=name, wanted=wanted)
            continue
        OP_MODEL_EVICTIONS_TOTAL.labels(model=name).inc()
        logger.info('model_evicted', model=name, wanted=wanted)
        return [name]
    return []
