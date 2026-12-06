"""A job that meets "the models are still loading" waits for them; it never fails its items.

A fresh install loads its Triton models for minutes (about 31 minutes on a loaded host) after the
containers are up, and a model server that restarts does the same again. The frame engine answers
``UNAVAILABLE`` meanwhile, which the code raises as
:class:`~src.core.exceptions.EngineUnavailableError`. A request refuses that with 503 and
``Retry-After`` (``engine_unavailable_response``); a job has no caller to refuse to, so it waits:
:func:`retry_while_models_load` runs one unit of the job's work (a slice, a chunk, a batch) and,
when it raises that error while a required model is not READY, records "waiting for models (n of
m)" in the job's progress and runs it again after a bounded exponential backoff.

Why not Celery's ``self.retry`` or ``autoretry_for`` (Celery tasks guide, "Retrying"): ``retry``
sends a new message with the same task id, and a job's state lives in the ``jobs`` row, which the
wrapper claims once per delivery and fences with an attempt budget. A re-delivery would consume
attempts and have to move the row back to ``queued`` first, while the wait here holds the lease
(the heartbeat keeps running) and spends no attempt. The backoff is the policy Celery documents
for ``retry_backoff`` (exponential, capped); ``src.tasks.runtime.gpu_claim`` waits for the GPU
arbiter the same way.

A model the server was not told to preload (``OP_TRITON_ON_DEMAND=true`` and ``OP_TRITON_PRELOAD``,
``src.clients.model_residency``) is not waited for either: it is loaded and the work runs again at once.
Readiness counts it as loadable (``src.services.models.model_readiness``), so an idle unload never
looks like a model that is still loading.

What is *not* waited for: an engine error while every required model is READY (a real fault: it
propagates with its own text), and a model that will not load by waiting (not in the repository,
a size mismatch, a load that failed with a reason): :class:`ModelsNotLoadableError` names it at
once. Triton's repository index carries ``state`` and ``reason`` per model
(https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_model_repository.md);
the "will not load" rule is the one ``scripts/lib/api_ready.sh`` applies for ``openprocessor start``.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from src.clients import model_residency
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.domain.job_failure import JobFailedError
from src.services.models.model_readiness import (
    UNLOADED_REASON,
    models_not_ready,
    models_unloaded,
    on_demand_model_names,
    required_model_names,
)
from src.services.models.triton_control import TritonControlService
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

logger = get_logger(__name__)

WAIT_STAGE = 'waiting_for_models'
#: The longest one wait for the models runs, the bound ``./openprocessor start`` waits by default.
WAIT_BUDGET_S = 3600.0
BACKOFF_START_S = 2.0
BACKOFF_CAP_S = 15.0


@dataclass(frozen=True)
class ModelsState:
    """What Triton's repository index says about the required models."""

    required: int
    waiting: tuple[Mapping[str, str], ...] = ()
    unreadable: str = ''
    #: On-demand models that are not READY and are not loading or broken: a call loads them.
    unloaded: tuple[str, ...] = ()

    @property
    def ready(self) -> int:
        return max(self.required - len(self.waiting), 0)

    @property
    def all_ready(self) -> bool:
        return not self.waiting and not self.unreadable

    @property
    def broken(self) -> tuple[Mapping[str, str], ...]:
        """The models that will not load by waiting; only when every unready model is one."""
        gone = tuple(m for m in self.waiting if will_not_load(m['state'], m['reason']))
        return gone if gone and len(gone) == len(self.waiting) else ()

    def detail(self) -> dict[str, Any]:
        """The wire form: counts and the models not READY, as ``/ready`` reports them."""
        return {
            'ready': self.ready,
            'required': self.required,
            'not_ready': [dict(m) for m in self.waiting],
        }

    def summary(self) -> str:
        if self.unreadable:
            return f'the model server cannot be asked: {self.unreadable}'
        names = ', '.join(f'{m["name"]} ({m["state"]})' for m in self.waiting[:4])
        more = f', and {len(self.waiting) - 4} more' if len(self.waiting) > 4 else ''
        return f'models still loading ({self.ready} of {self.required} READY): {names}{more}'


class ModelsNotLoadableError(JobFailedError):
    """A required model will not load by waiting: it fails the job at once, naming the model."""

    def __init__(self, state: ModelsState) -> None:
        rows = '; '.join(
            f'{m["name"]} ({m["state"]}): {m["reason"] or "no reason given"}' for m in state.broken
        )
        super().__init__('model_unavailable', f'a required model will not load: {rows}')


class ModelsStillLoadingError(JobFailedError):
    """The models were still loading when the wait's bound ran out."""

    def __init__(self, state: ModelsState, budget_s: float) -> None:
        super().__init__(
            'models_not_ready', f'{state.summary()}; waited {budget_s:.0f} s, run the job again'
        )


class WaitReporter(Protocol):
    """The part of ``JobContext`` (or a run's control) the wait needs."""

    def cancelled(self) -> bool: ...

    async def progress(
        self,
        done: int,
        total: int | None = None,
        stage: str | None = None,
        counters: Mapping[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> None: ...


class ModelWaitCancelledError(Exception):
    """The job was cancelled while it waited for the models: the caller ends as for any cancel."""


def will_not_load(state: str, reason: str) -> bool:
    """Whether waiting cannot fix the model: not in the repository, a size that does not match,
    or a load that failed (``UNAVAILABLE`` with a reason other than Triton's plain "unloaded")."""
    if state in ('MISSING', 'MISCONFIGURED'):
        return True
    if state == 'UNAVAILABLE':
        return bool(reason) and UNLOADED_REASON not in reason.lower()
    return False


async def read_models_state(timeout_s: float = 10.0) -> ModelsState:
    """One repository-index read, bounded; an unreachable server is "waiting", never "ready"."""
    required = required_model_names()
    on_demand = on_demand_model_names(required)
    try:
        index = await asyncio.wait_for(
            TritonControlService().get_repository_index(), timeout=timeout_s
        )
    except (UpstreamError, TimeoutError) as exc:
        return ModelsState(len(required), unreadable=type(exc).__name__)
    waiting = tuple(models_not_ready(index, required, on_demand))
    held = {m['name'] for m in waiting}
    unloaded = tuple(n for n in models_unloaded(index, on_demand) if n not in held)
    return ModelsState(len(required), waiting, unloaded=unloaded)


async def load_unloaded_models(names: Sequence[str]) -> None:
    """Load each on-demand model with the same client the engine calls use. A load that fails
    raises: the work meets a fault, it is not hidden."""
    from src.app.resources import get_async_triton_pool

    pool = get_async_triton_pool()
    for name in names:
        await model_residency.ensure_loaded(pool, name)


async def retry_while_models_load[T](
    work: Callable[[], Awaitable[T]],
    reporter: WaitReporter,
    *,
    done: int = 0,
    total: int | None = None,
    read_state: Callable[[], Awaitable[ModelsState]] | None = None,
    load: Callable[[Sequence[str]], Awaitable[None]] = load_unloaded_models,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    """Run ``work``; while it raises :class:`EngineUnavailableError` and the models are loading,
    record the wait in the job's progress (``done`` and ``total`` are the job's own, so the bar
    does not move) and run it again after a bounded backoff.

    ``work`` must be safe to run again from its start: it is the unit the job already redoes
    after a crash (a slice before its checkpoint, a chunk whose ledger rows are still pending).

    Raises:
        ModelWaitCancelledError: the job was cancelled while it waited.
        ModelsNotLoadableError: a required model will not load by waiting.
        ModelsStillLoadingError: the models were still loading after ``WAIT_BUDGET_S``.
        EngineUnavailableError: every required model is READY or loadable on demand and none is
            left to load, so the error is not a load.
    """
    deadline = clock() + WAIT_BUDGET_S
    delay = BACKOFF_START_S
    while True:
        try:
            return await work()
        except EngineUnavailableError:
            state = await (read_state or read_models_state)()
            if state.all_ready:
                if not state.unloaded or clock() >= deadline:
                    raise
                await load(state.unloaded)
                continue
            if state.broken:
                raise ModelsNotLoadableError(state) from None
            if clock() >= deadline:
                raise ModelsStillLoadingError(state, WAIT_BUDGET_S) from None
        if reporter.cancelled():
            raise ModelWaitCancelledError
        logger.warning('job_waiting_for_models', summary=state.summary(), retry_in_s=delay)
        await reporter.progress(
            done,
            total,
            WAIT_STAGE,
            {'models_ready': state.ready, 'models_required': state.required},
            force=True,
        )
        await sleep(min(delay, max(deadline - clock(), 0.0)))
        delay = min(delay * 2, BACKOFF_CAP_S)


async def wait_while_models_load(
    should_stop: Callable[[], bool],
    *,
    sleep_s: float = 10.0,
    read_state: Callable[[], Awaitable[ModelsState]] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> ModelsState:
    """For a long-lived worker with no job row: block while the required models are loading.

    Returns the state once every model is READY, when one will not load by waiting (the caller
    goes on, and its own work then fails closed and stays pending), or when ``should_stop`` says
    so. The worker holds nothing meanwhile: it claims no crop, so none is touched while the models
    load."""
    first = True
    while True:
        state = await (read_state or read_models_state)()
        if state.all_ready or state.broken or should_stop():
            if not first:
                logger.info('models_loading_done', summary=state.summary())
            return state
        if first:
            logger.warning('models_loading_pausing', summary=state.summary())
            first = False
        await sleep(sleep_s)
