"""Load models on first use: the engine loads only its start list.

The server is the frame engine: repository calls go through
:class:`~src.clients.engine_control.EngineControl` (the sync text path through a sync ``tritonclient``
channel on the same engine, the KServe v2 protocol the engine speaks).

``OP_MODEL_PRELOAD`` names the models the frame engine loads at start (compose hands the list to the
engine as ``OP_FRAME_ENGINE_PRELOAD``; the engine loads only those). Every other model of the repository
loads when a call needs it, so the models an install does not use take no GPU memory. Every endpoint
still answers: a client runs its call as it is, and only when the call fails asks the engine whether the
model is READY, has the engine load it (the model control API, ``RepositoryModelLoad``) when it is not,
and runs the call once more (:func:`call_reloading`). A call that answers asks the engine nothing about
its models. A job that knows its models loads them ahead (:func:`load_unloaded`). A load that fails
fails the call; nothing is skipped silently.

The engine refuses a load of a loaded model (FAILED_PRECONDITION, "unload it first"), so a READY model is
never asked for again, and a load that errors because another API worker's load won is accepted when the
model is READY afterwards. There is no process-local memo of what is loaded, so a model unloaded by hand
or lost to an engine restart is loaded again; a model the engine is still loading is waited for
(:func:`_ready_after_failed_load`), so concurrent callers need no lock here.

A load the card cannot hold (``RESOURCE_EXHAUSTED``) is tried again after the caller's :class:`MakeRoom`
policy unloaded an idle model, as long as it unloads one; then the refusal stands.

Idle models are unloaded again by ``op.periodic.model_idle_unload`` (``OP_MODEL_IDLE_UNLOAD_S``,
``src/services/models/idle_unload.py``). A call refused as not ready whose model another caller loaded
in the meantime is run once more too; a second failure fails the call.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Protocol

from src.config.engine_client import engine_headers
from src.config.env import env_int, env_str
from src.config.footprint import SMALL_MIN_FREE_MIB
from src.domain import model_sets
from src.domain.frame_engine_wire import MODEL_NAME as ENGINE_MODEL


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

    def is_model_ready(
        self, model_name: str, *, headers: dict[str, str], client_timeout: float
    ) -> bool: ...
    def load_model(
        self, model_name: str, *, headers: dict[str, str], client_timeout: float
    ) -> None: ...
    def get_model_repository_index(
        self, *, as_json: bool, headers: dict[str, str], client_timeout: float
    ) -> Any: ...
    def get_inference_statistics(
        self, model_name: str, *, as_json: bool, headers: dict[str, str], client_timeout: float
    ) -> Any: ...
    def unload_model(
        self, model_name: str, *, headers: dict[str, str], client_timeout: float
    ) -> None: ...


class MakeRoom(Protocol):
    """Unload idle models so that ``wanted`` fits on the card; the names it unloaded, an empty list when
    nothing more can go. A model of ``keep`` (the models of the caller's own job) is never unloaded.

    Injected by the caller: this module never imports ``src.services``."""

    async def __call__(self, wanted: str, keep: Collection[str]) -> list[str]: ...


class MakeRoomSync(Protocol):
    """:class:`MakeRoom` for the sync path (a worker thread)."""

    def __call__(self, wanted: str, keep: Collection[str]) -> list[str]: ...


class MayLoad(Protocol):
    """Asked right before each load of ``wanted``; raises
    :class:`~src.clients.engine_control.CardClaimedError` when the card is not the caller's to load on.
    Injected by the caller, as :class:`MakeRoom` is."""

    async def __call__(self, wanted: str) -> None: ...


def loads_on_demand(model_name: str) -> bool:
    """Whether a call to ``model_name`` first makes sure the engine has it loaded: every model of the
    repository. The engine's own model (``frame_engine``) is not one, it serves as soon as the engine does."""
    return model_name != ENGINE_MODEL


#: ``OP_MODEL_IDLE_UNLOAD_S`` when it is unset: no timer, as on a ``standard`` card. The installer writes 300 for
#: the small cards, long enough to ride out a pause between two uploads and short enough to free the card.
DEFAULT_IDLE_UNLOAD_S = 0


def idle_unload_s() -> int:
    """``OP_MODEL_IDLE_UNLOAD_S``: seconds a base model may sit unused before it is unloaded; 0 turns the
    timer off. A value that is not a whole number of at least 0 is refused, never read as the default."""
    return env_int('OP_MODEL_IDLE_UNLOAD_S', DEFAULT_IDLE_UNLOAD_S, minimum=0)


def start_list() -> tuple[str, ...]:
    """The start list in the order the engine loads it: the models of ``OP_MODEL_PRELOAD``. Unset or blank, the engine loads the compose file's
    default, which is the PE library's list with faces on whatever this install's encoder and switches are."""
    names = [n.strip() for n in env_str('OP_MODEL_PRELOAD').split(',') if n.strip()]
    if names:
        return tuple(dict.fromkeys(names))
    return model_sets.start_list(encoder='pe', faces=True, free_mib=SMALL_MIN_FREE_MIB)


def preloaded_models() -> frozenset[str]:
    """The models of :func:`start_list`, for a membership test."""
    return frozenset(start_list())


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
    if client.is_model_ready(model_name, headers=engine_headers(), client_timeout=READY_TIMEOUT_S):
        return
    unloaded: list[str] = []
    while True:
        try:
            client.load_model(model_name, headers=engine_headers(), client_timeout=LOAD_TIMEOUT_S)
            return
        except Exception as exc:
            from src.utils.retry import note_refused_sign_in

            if note_refused_sign_in(exc):
                raise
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
                raise refusal.still_short(unloaded, keep) from exc
            unloaded += freed


def call_reloading_sync[T](
    client: _SyncClient,
    model_name: str,
    call: Callable[[], T],
    *,
    errors: tuple[type[Exception], ...],
    make_room: MakeRoomSync | None = None,
) -> T:
    """:func:`call_reloading` for one model on the sync path: ``call`` runs as it is, and only when it
    raises one of ``errors`` is the engine asked; ``call`` runs once more when the model turns out not to
    be loaded and is loaded, or when the engine refused it as not ready and the model is ready by now.
    A call that answers costs nothing extra.

    Whatever the engine's client raises in the end, a stream cut by an engine that stops included, is a
    ``RetryExhaustedError``: the app answers that one with a 503."""
    # Imported here: the Celery app imports this module, and tritonclient must stay out of it.
    from tritonclient.utils import InferenceServerException

    from src.utils.retry import RetryExhaustedError

    try:
        return _run_reloading_sync(client, model_name, call, errors, make_room)
    except InferenceServerException as exc:
        raise RetryExhaustedError(
            f'The frame engine did not answer {model_name!r}: {exc}', last_error=exc
        ) from exc


def _run_reloading_sync[T](
    client: _SyncClient,
    model_name: str,
    call: Callable[[], T],
    errors: tuple[type[Exception], ...],
    make_room: MakeRoomSync | None,
) -> T:
    from src.utils.retry import note_refused_sign_in

    try:
        return call()
    except errors as exc:
        if note_refused_sign_in(exc) or not _worth_another_run_sync(
            client, model_name, exc, make_room
        ):
            raise
        return call()


def _worth_another_run_sync(
    client: _SyncClient, model_name: str, failure: Exception, make_room: MakeRoomSync | None
) -> bool:
    """Whether ``model_name`` was not loaded and has been loaded now, or ``failure`` is the engine's "not
    ready" refusal and the model is ready (another caller loaded it). An engine that cannot be asked is
    no evidence of either."""
    # Imported here: the Celery app imports this module, and tritonclient must stay out of it.
    from tritonclient.utils import InferenceServerException

    from src.utils.retry import is_not_ready_refusal

    if not loads_on_demand(model_name):
        return False
    try:
        if client.is_model_ready(
            model_name, headers=engine_headers(), client_timeout=READY_TIMEOUT_S
        ):
            return is_not_ready_refusal(failure)
    except InferenceServerException:
        return False
    ensure_loaded_sync(client, model_name, make_room=make_room)
    return True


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


async def ensure_loaded(
    model_name: str,
    *,
    keep: Collection[str] = (),
    make_room: MakeRoom | None = None,
    may_load: MayLoad | None = None,
    url: str | None = None,
) -> bool:
    """Make ``model_name`` READY on the engine when it loads on demand (:func:`loads_on_demand`); every
    call is bounded by ``client_timeout``. ``True`` when the model was not READY and has been loaded.

    A load the card cannot hold calls ``make_room`` and is tried again while that unloads a model; when it
    unloads none the engine's refusal is raised, naming what was unloaded. ``keep`` is handed to it.
    ``may_load`` is asked first, and only when the model has to be loaded (:class:`MayLoad`).
    ``url`` is the engine asked, else the configured one."""
    if not loads_on_demand(model_name):
        return False
    # Imported here: engine_control rests on ``src.utils.retry``, which imports tritonclient, and the
    # Celery app imports this module (tests/tasks/test_no_cuda_import.py).
    from src.clients.engine_control import EngineControl, EngineControlError
    from src.utils.retry import note_refused_sign_in

    control = EngineControl() if url is None else EngineControl(url)
    if await control.is_ready(model_name):
        return False
    if may_load is not None:
        await may_load(model_name)
    unloaded: list[str] = []
    while True:
        try:
            await control.load(model_name)
            return True
        except EngineControlError as exc:
            if note_refused_sign_in(exc):
                raise
            if await _ready_after_failed_load(control, model_name):
                return True
            if make_room is None or not exc.card_full:
                raise
            freed = await make_room(model_name, keep)
            if not freed:
                raise exc.still_short(unloaded, keep) from exc
            unloaded += freed


async def load_unloaded(
    models: Iterable[str],
    *,
    keep: Collection[str] = (),
    make_room: MakeRoom | None = None,
    may_load: MayLoad | None = None,
    url: str | None = None,
) -> list[str]:
    """Load each of ``models`` that is not READY; the names that were loaded. Nothing is asked for the
    engine's own model (:func:`loads_on_demand`). A load that fails raises.

    ``make_room`` frees the card for a load that does not fit (:func:`ensure_loaded`); all of ``models``
    and of ``keep`` stay on it, so one job never evicts its own models."""
    wanted = list(dict.fromkeys(models))
    held = (*keep, *wanted)
    return [
        name
        for name in wanted
        if loads_on_demand(name)
        and await ensure_loaded(name, keep=held, make_room=make_room, may_load=may_load, url=url)
    ]


async def call_reloading[T](
    models: Iterable[str],
    call: Callable[[], Awaitable[T]],
    *,
    errors: tuple[type[Exception], ...],
    failed: Callable[[Any], bool],
    keep: Collection[str] = (),
    make_room: MakeRoom | None = None,
    may_load: MayLoad | None = None,
    url: str | None = None,
) -> T:
    """Run ``call``; when it fails (raises one of ``errors`` that ``failed`` accepts, or returns a
    result ``failed`` rejects) and one of ``models`` turns out not to be READY, load it and run
    ``call`` once more. It also runs once more when it raised the engine's "not ready" refusal and every
    model is READY by now: another caller loaded it in between.

    Both are evidence that the model was not there when the call used it, so a photo that fails for any
    other reason fails once. The second outcome, good or bad, is the call's. A load the engine refuses
    raises its own error, and so does a load ``may_load`` holds back; an engine that cannot be asked is no
    evidence, so the call's own outcome stands.
    """
    wanted = tuple(models)

    async def worth_another_run(failure: object) -> bool:
        # Imported here for the reason given in ensure_loaded.
        from src.clients.engine_control import CardClaimedError, EngineControlError
        from src.utils.retry import is_not_ready_refusal, note_refused_sign_in

        try:
            if await load_unloaded(
                wanted, keep=keep, make_room=make_room, may_load=may_load, url=url
            ):
                return True
        except CardClaimedError:
            raise
        except EngineControlError as exc:
            if exc.refused or note_refused_sign_in(exc):
                raise
            return False
        return isinstance(failure, BaseException) and is_not_ready_refusal(failure)

    from src.utils.retry import note_refused_sign_in

    try:
        result = await call()
    except errors as exc:
        if note_refused_sign_in(exc) or not failed(exc) or not await worth_another_run(exc):
            raise
        return await call()
    if failed(result) and await worth_another_run(result):
        return await call()
    return result
