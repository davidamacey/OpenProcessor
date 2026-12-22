"""Load models on first use when the engine preloads only some of them.

The server is the frame engine: repository calls go through
:class:`~src.clients.engine_control.EngineControl` (the sync text path through a sync ``tritonclient``
channel on the same engine, the KServe v2 protocol the engine speaks).

``OP_MODEL_PRELOAD`` names the models the frame engine loads at start (compose hands the list to the
engine as ``OP_FRAME_ENGINE_PRELOAD``; the engine loads only those).
With ``OP_MODEL_ON_DEMAND=true`` every other model of the repository loads when a client is about to
call it, which frees the GPU memory of the models a footprint does not use (the models of the embedding family
``OP_CORE_ENCODER`` does not name and the opt-in models, the pose model, load this way whatever the switch says:
:func:`inactive_encoder_models`, :func:`opt_in_models`). Every endpoint still
answers: the client first makes sure the model is READY and asks the engine (the model control API,
``RepositoryModelLoad``) to load it when it is not. A load that fails fails the
call; nothing is skipped silently.

The engine refuses a load of a loaded model (FAILED_PRECONDITION, "unload it first"), so a READY model is
never asked for again, and a load that errors because another API worker's load won is accepted when the
model is READY afterwards. Readiness is asked of the engine on every call (no process-local memo), so a
model unloaded by hand or lost to an engine restart is loaded again; a model the engine is still loading is
waited for (:func:`_ready_after_failed_load`), so concurrent callers need no lock here.

A load the card cannot hold (``RESOURCE_EXHAUSTED``) is tried again after the caller's :class:`MakeRoom`
policy unloaded an idle model, as long as it unloads one; then the refusal stands.

Idle models are unloaded again by ``op.periodic.model_idle_unload`` (``OP_MODEL_IDLE_UNLOAD_S``,
``src/services/models/idle_unload.py``). A call that fails because its model went away is run once more
after the model is loaded again (:func:`call_reloading`); a second failure fails the call.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Protocol

from src.config.env import env_int, env_str
from src.config.footprint import triton_on_demand
from src.config.settings import TritonModelConfig


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable

    from src.clients.engine_control import EngineControl


#: tritonclient ``client_timeout`` (the longest the call may take end to end, DEADLINE_EXCEEDED
#: after it) of a readiness read, and of a model load.
READY_TIMEOUT_S = 5.0
LOAD_TIMEOUT_S = 120.0
#: The longest a model that is LOADING (maybe waiting its turn behind other loads) is waited for.
LOAD_WAIT_S = 1800.0
#: How often the engine's index is read while a model another caller asked to load is LOADING.
LOADING_POLL_S = 0.5


class _SyncClient(Protocol):
    """What the sync path asks of a ``tritonclient.grpc`` client on the engine: ready and load here; the
    index (of a load the engine refused), and the statistics and unload of a ``make_room`` policy, through
    :class:`~src.clients.engine_control.SyncEngineControl`."""

    def is_model_ready(self, model_name: str, *, client_timeout: float) -> bool: ...
    def load_model(self, model_name: str, *, client_timeout: float) -> None: ...
    def get_model_repository_index(self, *, as_json: bool, client_timeout: float) -> Any: ...
    def get_inference_statistics(
        self, model_name: str, *, as_json: bool, client_timeout: float
    ) -> Any: ...
    def unload_model(self, model_name: str, *, client_timeout: float) -> None: ...


class MakeRoom(Protocol):
    """Unload idle models so that ``wanted`` fits on the card; the names it unloaded, an empty list when
    nothing more can go. A model of ``keep`` (the models of the caller's own job) is never unloaded.

    Injected by the caller: this module never imports ``src.services``."""

    async def __call__(self, wanted: str, keep: Collection[str]) -> list[str]: ...


class MakeRoomSync(Protocol):
    """:class:`MakeRoom` for the sync path (a worker thread)."""

    def __call__(self, wanted: str, keep: Collection[str]) -> list[str]: ...


def on_demand() -> bool:
    """``OP_MODEL_ON_DEMAND``. A value that is not a boolean is refused, never read as the default."""
    return triton_on_demand()


def inactive_encoder_models() -> frozenset[str]:
    """The models of the embedding family ``OP_CORE_ENCODER`` does not name.

    A default install preloads only the active family (``scripts/lib/compose_files.sh``), so the models of
    the other one, which a library may still choose, sit unloaded until a call needs them. They load on
    demand whatever ``OP_MODEL_ON_DEMAND`` says; every other model keeps the rule of that switch. A model
    that was never installed fails to load and the call fails with the engine's answer, never silently.
    """
    models = TritonModelConfig
    if models.CORE_ENCODER == 'pe':
        return frozenset({models.CLIP_IMAGE_MODEL, models.CLIP_TEXT_MODEL})
    return frozenset({models.PE_IMAGE_MODEL, models.PE_CROP_MODEL, models.PE_TEXT_MODEL})


def opt_in_models() -> frozenset[str]:
    """The models a choice may name that no install preloads: the pose model (``OP_POSE_MODEL``).

    Like the inactive embedding family they sit unloaded until a call needs them, so they load on demand
    whatever ``OP_MODEL_ON_DEMAND`` says; a model that was never installed fails to load and the call
    fails with the engine's answer, never silently.
    """
    return frozenset({TritonModelConfig.POSE_MODEL})


def loads_on_demand(model_name: str) -> bool:
    """Whether a call to ``model_name`` first makes sure the engine has it loaded: every model under
    ``OP_MODEL_ON_DEMAND``, the models of the inactive embedding family and the opt-in models always."""
    return on_demand() or model_name in inactive_encoder_models() | opt_in_models()


#: ``OP_MODEL_IDLE_UNLOAD_S`` when it is unset: five minutes, long enough to ride out a pause between two uploads and short enough to free the card.
DEFAULT_IDLE_UNLOAD_S = 300


def idle_unload_s() -> int:
    """``OP_MODEL_IDLE_UNLOAD_S``: seconds a base model may sit unused before it is unloaded; 0 turns the
    tick off. A value that is not a whole number of at least 0 is refused, never read as the default."""
    return env_int('OP_MODEL_IDLE_UNLOAD_S', DEFAULT_IDLE_UNLOAD_S, minimum=0)


def preloaded_models() -> frozenset[str] | None:
    """The models of ``OP_MODEL_PRELOAD``, or ``None`` when it is unset (the compose default, every
    model of the stock list, applies and the API cannot tell which models were left out)."""
    names = [n.strip() for n in env_str('OP_MODEL_PRELOAD').split(',') if n.strip()]
    return frozenset(names) if names else None


def ensure_loaded_sync(
    client: _SyncClient,
    model_name: str,
    *,
    keep: Collection[str] = (),
    make_room: MakeRoomSync | None = None,
) -> None:
    """``client`` is a sync ``tritonclient.grpc`` client on the engine (the caller picks its address
    with :func:`src.services.sync_model.engine_client`); both calls are bounded by ``client_timeout``."""
    if not loads_on_demand(model_name):
        return
    if client.is_model_ready(model_name, client_timeout=READY_TIMEOUT_S):
        return
    unloaded: list[str] = []
    while True:
        try:
            client.load_model(model_name, client_timeout=LOAD_TIMEOUT_S)
            return
        except Exception as exc:
            if _ready_after_failed_load_sync(client, model_name):
                return
            if make_room is None:
                raise
            from src.clients.engine_control import load_failure

            refusal = load_failure(model_name, exc)
            if not refusal.card_full:
                raise
            freed = make_room(model_name, keep)
            if not freed:
                raise refusal.still_short(unloaded) from exc
            unloaded += freed


def _settled(rows: list[dict[str, str]], model_name: str, deadline: float) -> bool | None:
    """What one index read says a refused load left behind: ``True`` the model serves, ``False`` it will
    not, ``None`` it is still loading and ``deadline`` has not passed."""
    states = {row['state'] for row in rows if row['name'] == model_name}
    if 'READY' in states:
        return True
    if 'LOADING' not in states or time.monotonic() >= deadline:
        return False
    return None


async def _ready_after_failed_load(control: EngineControl, model_name: str) -> bool:
    """Whether a load the engine refused left the model READY: another caller's load won, or is still
    LOADING (the registry refuses a second load of a model that is loading), which is waited for
    until ``LOAD_WAIT_S`` has passed in all. One index read per turn answers both questions, so a model
    cannot turn READY between two reads and be taken for neither."""
    deadline = time.monotonic() + LOAD_WAIT_S
    while (ready := _settled(await control.index(), model_name, deadline)) is None:
        await asyncio.sleep(LOADING_POLL_S)
    return ready


def _ready_after_failed_load_sync(client: _SyncClient, model_name: str) -> bool:
    """:func:`_ready_after_failed_load` for the sync path (a worker thread)."""
    from src.clients.engine_control import SyncEngineControl

    control = SyncEngineControl(client)
    deadline = time.monotonic() + LOAD_WAIT_S
    while (ready := _settled(control.read_index(), model_name, deadline)) is None:
        time.sleep(LOADING_POLL_S)
    return ready


async def is_ready(model_name: str) -> bool:
    """Whether ``model_name`` is READY on the engine. An engine that cannot be asked raises
    :class:`~src.clients.engine_control.EngineControlError`."""
    from src.clients.engine_control import EngineControl

    return await EngineControl().is_ready(model_name)


async def ensure_loaded(
    model_name: str, *, keep: Collection[str] = (), make_room: MakeRoom | None = None
) -> bool:
    """Make ``model_name`` READY on the engine when it loads on demand (:func:`loads_on_demand`); every
    call is bounded by ``client_timeout``. ``True`` when the model was not READY and has been loaded.

    A load the card cannot hold calls ``make_room`` and is tried again while that unloads a model; when it
    unloads none the engine's refusal is raised, naming what was unloaded. ``keep`` is handed to it."""
    if not loads_on_demand(model_name):
        return False
    # Imported here: engine_control rests on ``src.utils.retry``, which imports tritonclient, and the
    # Celery app imports this module (tests/tasks/test_no_cuda_import.py).
    from src.clients.engine_control import EngineControl, EngineControlError

    control = EngineControl()
    if await control.is_ready(model_name):
        return False
    unloaded: list[str] = []
    while True:
        try:
            await control.load(model_name)
            return True
        except EngineControlError as exc:
            if await _ready_after_failed_load(control, model_name):
                return True
            if make_room is None or not exc.card_full:
                raise
            freed = await make_room(model_name, keep)
            if not freed:
                raise exc.still_short(unloaded) from exc
            unloaded += freed


async def load_unloaded(
    models: Iterable[str], *, keep: Collection[str] = (), make_room: MakeRoom | None = None
) -> list[str]:
    """Load each of ``models`` that is not READY; the names that were loaded. Nothing is asked for a
    model that does not load on demand (:func:`loads_on_demand`). A load that fails raises.

    ``make_room`` frees the card for a load that does not fit (:func:`ensure_loaded`); all of ``models``
    and of ``keep`` stay on it, so one job never evicts its own models."""
    wanted = list(dict.fromkeys(models))
    held = (*keep, *wanted)
    return [
        name
        for name in wanted
        if loads_on_demand(name) and await ensure_loaded(name, keep=held, make_room=make_room)
    ]


async def call_reloading[T](
    models: Iterable[str],
    call: Callable[[], Awaitable[T]],
    *,
    errors: tuple[type[Exception], ...],
    failed: Callable[[Any], bool],
    keep: Collection[str] = (),
    make_room: MakeRoom | None = None,
) -> T:
    """Run ``call``; when it fails (raises one of ``errors`` that ``failed`` accepts, or returns a
    result ``failed`` rejects) and one of ``models`` turns out not to be READY, load it and run
    ``call`` once more.

    The retry happens only when a model was actually loaded: that is the evidence that an idle
    unload took the model between the caller's readiness check and the server's use of it, so
    a photo that fails for any other reason fails once, as before. The second outcome, good or bad, is
    the call's. A load that fails raises its own error.
    """
    wanted = tuple(models)
    try:
        result = await call()
    except errors as exc:
        if not failed(exc) or not await load_unloaded(wanted, keep=keep, make_room=make_room):
            raise
        return await call()
    if failed(result) and await load_unloaded(wanted, keep=keep, make_room=make_room):
        return await call()
    return result
